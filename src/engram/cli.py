"""Typer CLI for engram-lm (`engram`)."""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, Literal, TypeVar

import httpx
import typer
import uvicorn
from openai import APIConnectionError, AsyncOpenAI
from rich.console import Console
from rich.panel import Panel
from rich.tree import Tree

from engram.config import EngramSettings, get_settings
from engram.evals.framework import (
    EvalSuite,
    GradeMode,
    make_openai_rag_runner,
    run_comparative_benchmark,
)
from engram.evals.noise_benchmark import REAL_CORPUS_BENCHMARK_CASES, run_noise_benchmark
from engram.local_llm import LocalChatClient, clear_local_model_cache
from engram.protocol.engine import InterrogationEngine, InterrogationResult, QAProbe
from engram.protocol.memory_client import LocalMemoryClient, MemoryModelClient
from engram.protocol.router import CartridgeRouter
from engram.resources import ResourceGuardError, preflight_check
from engram.server.app import create_app
from engram.shared_mlx import SharedMLXHandle, get_shared_mlx_handle
from engram.synth.pipeline import ReflectionSynthesizer
from engram.synth.tracker import save_corpus_state, scan_corpus_changes
from engram.train.dataset import AdapterManifest
from engram.train.merger import MergeMethod, compute_proportional_alpha, merge_adapters
from engram.train.mlx_trainer import train_mlx_lora
from engram.train.packager import (
    inspect_cartridge,
    pack_cartridge,
    pull_cartridge,
    push_cartridge,
    unpack_cartridge,
)
from engram.train.torch_trainer import train_torch_lora

app = typer.Typer(
    name="engram",
    help="Local parametric memory for LLMs implementing MeMo: Memory as a Model.",
    no_args_is_help=True,
)
console = Console()
_T = TypeVar("_T")

DEFAULT_LOCAL_EM_MODEL = "Qwen/Qwen2.5-3B-Instruct"


def _resolve_local_model(configured_model: str) -> str:
    """Return a HuggingFace/MLX repo ID when running in local mode."""
    if "/" in configured_model and ":" not in configured_model:
        return configured_model
    return DEFAULT_LOCAL_EM_MODEL


def _run_with_connection_hint(coro: Coroutine[Any, Any, _T], base_url: str) -> _T:
    """Execute an async coroutine and display a helpful hint on LLM connection failure."""
    try:
        return asyncio.run(coro)
    except (APIConnectionError, httpx.ConnectError, ConnectionError) as exc:
        _print_connection_error(base_url, exc)
        raise typer.Exit(code=1) from exc
    except RuntimeError as exc:
        if "Connection error" in str(exc) or "ConnectError" in str(exc):
            _print_connection_error(base_url, exc)
            raise typer.Exit(code=1) from exc
        raise


def _guard_memory(operation: str, estimated_gb: float, force_memory: bool) -> None:
    if force_memory:
        return
    try:
        preflight_check(operation=operation, estimated_gb=estimated_gb)
    except ResourceGuardError as exc:
        console.print(Panel(str(exc), title="Resource Guardrail", border_style="red"))
        raise typer.Exit(code=1) from exc


def _print_connection_error(base_url: str, exc: Exception) -> None:
    console.print(
        Panel(
            f"[bold red]Could not connect to LLM endpoint:[/bold red] {base_url}\n"
            f"[dim]{exc}[/dim]\n\n"
            "[bold]How to fix:[/bold]\n"
            "  1. Run 100% locally on Apple Silicon with [cyan]--local[/cyan] "
            "(or set [cyan]EM_BASE_URL=local[/cyan] in .env).\n"
            "  2. Or start Ollama / LM Studio / an OpenAI-compatible server and "
            "set [cyan]EM_BASE_URL[/cyan], [cyan]EM_API_KEY[/cyan], and [cyan]EM_MODEL[/cyan] in .env.",
            title="LLM Connection Error",
            border_style="red",
        )
    )


def _format_probe_answer(probe: QAProbe) -> str:
    color = "yellow" if probe.low_confidence else "green"
    low_tag = " - LOW" if probe.low_confidence else ""
    cart_tag = f" | {probe.adapter_name}" if probe.adapter_name else ""
    return (
        f"[{color}]A:[/{color}] {probe.answer} "
        f"[dim][{probe.confidence:.1%} confidence{low_tag}{cart_tag}][/dim]"
    )


def _render_trace(result: InterrogationResult) -> None:
    """Render the 3-stage interrogation trace as a Rich Tree and grounded answer Panel."""
    tree = Tree(f"[bold cyan]Interrogation Trace[/bold cyan] - {result.trace.query}")

    s1_branch = tree.add("[bold yellow]Stage 1: Grounding (Cast Wide)[/bold yellow]")
    for probe in result.trace.stage1.probes:
        node = s1_branch.add(f"[bold]Q:[/bold] {probe.question}")
        node.add(_format_probe_answer(probe))

    s2_branch = tree.add(
        f"[bold yellow]Stage 2: Entity Identification ({result.trace.stage2.final_status})[/bold yellow]"
    )
    if result.trace.stage2.identified_entities:
        s2_branch.add(
            "[bold]Entities:[/bold] " + ", ".join(result.trace.stage2.identified_entities)
        )
    for turn in result.trace.stage2.turns:
        t_node = s2_branch.add(
            f"Turn {turn.turn} [dim]({turn.decision.status})[/dim]: {turn.decision.reasoning}"
        )
        if turn.probe is not None:
            t_node.add(f"[bold]Q:[/bold] {turn.probe.question}")
            t_node.add(_format_probe_answer(turn.probe))

    if result.trace.stage2.adversarial_checks:
        adv_branch = s2_branch.add("[bold magenta]Adversarial Cross-Examination[/bold magenta]")
        for chk in result.trace.stage2.adversarial_checks:
            status_lbl = "[green]CORROBORATED[/green]" if chk.corroborated else "[red]REJECTED[/red]"
            c_node = adv_branch.add(f"{status_lbl}: {chk.claim}")
            c_node.add(f"[bold]Trap Q:[/bold] {chk.trap_question}")
            c_node.add(
                f"[dim]Trap A ({chk.trap_confidence:.1%} confidence):[/dim] {chk.trap_answer}"
            )
            if chk.tiebreaker_question:
                c_node.add(f"[bold]Tie-Breaker Q:[/bold] {chk.tiebreaker_question}")
                c_node.add(f"[dim]Tie-Breaker A:[/dim] {chk.tiebreaker_answer}")
            if chk.reason:
                c_node.add(f"[dim]Judge:[/dim] {chk.reason}")

    s3_branch = tree.add("[bold yellow]Stage 3: Answer Seeking (Verify & Synthesize)[/bold yellow]")
    if result.trace.stage3.verification_probe is not None:
        vp = result.trace.stage3.verification_probe
        v_node = s3_branch.add(f"[bold]Verify Q:[/bold] {vp.question}")
        v_node.add(_format_probe_answer(vp))
    s3_branch.add(f"[dim]Justification:[/dim] {result.justification}")

    console.print(tree)


def _effective_em_config(settings: EngramSettings, local: bool) -> tuple[str, str, str]:
    base_url = "local" if local else settings.em_base_url
    model = (
        _resolve_local_model(settings.em_model)
        if base_url.strip().lower() == "local"
        else settings.em_model
    )
    return base_url, settings.em_api_key, model


def _resolve_shared_handle(
    adapter_dir: Path, em_base_url: str, em_model: str
) -> SharedMLXHandle | None:
    """Return a SharedMLXHandle only when local MLX EM and MEM share the exact same base model."""
    if em_base_url.strip().lower() != "local":
        return None
    manifest_path = adapter_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    manifest = AdapterManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    if manifest.backend == "mlx" and manifest.base_model == em_model:
        return get_shared_mlx_handle(manifest.base_model, adapter_dir)
    return None


def _build_engine(
    adapter_dir: Path,
    local: bool = False,
    adapters_dir: Path | None = None,
) -> InterrogationEngine:
    settings = get_settings()
    base_url, api_key, model = _effective_em_config(settings, local=local)
    mem_client: MemoryModelClient
    shared_handle: SharedMLXHandle | None = None
    if adapters_dir is not None:
        em_client = (
            LocalChatClient(model=model) if base_url.strip().lower() == "local" else None
        )
        mem_client = CartridgeRouter.from_adapters_dir(
            adapters_dir=adapters_dir,
            em_client=em_client,
            em_model=model,
        )
    else:
        shared_handle = _resolve_shared_handle(adapter_dir, base_url, model)
        mem_client = LocalMemoryClient(adapter_dir=adapter_dir, shared_handle=shared_handle)
    return InterrogationEngine.from_config(
        em_base_url=base_url,
        em_api_key=api_key,
        em_model=model,
        mem_client=mem_client,
        max_grounding_questions=settings.max_grounding_questions,
        max_entity_turns=settings.max_entity_turns,
        dead_end_threshold=settings.dead_end_threshold,
        confidence_threshold=settings.mem_confidence_threshold,
        shared_handle=shared_handle,
    )


@app.command()
def ingest(
    corpus_dir: Path = typer.Argument(..., help="Directory containing .md, .txt, or .pdf files"),
    out: Path = typer.Option(
        Path("data/reflection.jsonl"), "--out", help="Output directory or .jsonl file path"
    ),
    valid_ratio: float = typer.Option(0.1, "--valid-ratio", help="Validation split ratio"),
    local: bool = typer.Option(
        False, "--local", help="Use local Apple Silicon MLX/Torch model for synthesis"
    ),
    force_memory: bool = typer.Option(
        False, "--force-memory", help="Bypass preflight unified-memory guardrail"
    ),
) -> None:
    """Run the 5-step Reflection QA synthesis pipeline and split into train/valid JSONL."""
    settings = get_settings()
    base_url = "local" if local else settings.effective_synth_base_url
    if base_url.strip().lower() == "local":
        _guard_memory("ingest --local", estimated_gb=4.0, force_memory=force_memory)
    raw_model = settings.effective_synth_model
    model = _resolve_local_model(raw_model) if base_url.strip().lower() == "local" else raw_model

    synthesizer = ReflectionSynthesizer.from_config(
        base_url=base_url,
        api_key=settings.effective_synth_api_key,
        model=model,
    )
    console.print(
        f"[cyan]Synthesizing Reflection QA pairs from[/cyan] {corpus_dir} "
        f"[dim](backend={base_url}, model={model})[/dim]..."
    )
    result = _run_with_connection_hint(
        synthesizer.run(corpus_dir=corpus_dir, out_path=out, valid_ratio=valid_ratio),
        base_url=base_url,
    )
    console.print(
        Panel(
            f"Total QA pairs: [bold]{result.total_pairs}[/bold]\n"
            f"Train split: [bold]{result.train_count}[/bold] -> {result.train_path}\n"
            f"Valid split: [bold]{result.valid_count}[/bold] -> {result.valid_path}",
            title="Ingestion Complete",
            border_style="green",
        )
    )


@app.command()
def train(
    data: Path = typer.Option(Path("data"), "--data", help="Directory with train.jsonl/valid.jsonl"),
    backend: Literal["mlx", "torch"] = typer.Option("mlx", "--backend", help="Training backend"),
    base_model: str = typer.Option(
        "Qwen/Qwen2.5-1.5B-Instruct", "--base-model", help="Base HuggingFace/MLX model ID"
    ),
    name: str = typer.Option("demo", "--name", help="Adapter name"),
    lora_rank: int = typer.Option(16, "--rank", help="LoRA rank"),
    lora_alpha: int = typer.Option(32, "--alpha", help="LoRA alpha"),
    iters: int = typer.Option(150, "--iters", help="MLX training iterations"),
    epochs: int = typer.Option(2, "--epochs", help="Torch training epochs"),
    force_memory: bool = typer.Option(
        False, "--force-memory", help="Bypass preflight unified-memory guardrail"
    ),
) -> None:
    """Fine-tune a parametric Memory Model (MEM) LoRA adapter with answer-only loss."""
    _guard_memory("train", estimated_gb=4.5, force_memory=force_memory)
    settings = get_settings()
    console.print(f"[cyan]Training MEM adapter '{name}' with backend={backend}...[/cyan]")
    if backend == "mlx":
        manifest = train_mlx_lora(
            data_path=data,
            base_model=base_model,
            adapter_name=name,
            output_root=settings.mem_adapter_dir,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            iters=iters,
        )
    else:
        manifest = train_torch_lora(
            data_path=data,
            base_model=base_model,
            adapter_name=name,
            output_root=settings.mem_adapter_dir,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            epochs=epochs,
        )

    console.print(
        Panel(
            f"Adapter: [bold]{manifest.name}[/bold] ({manifest.backend})\n"
            f"Base model: {manifest.base_model}\n"
            f"Train samples: {manifest.train_samples} | Valid samples: {manifest.valid_samples}\n"
            f"Saved to: {manifest.adapter_dir}/manifest.json",
            title="MEM Training Complete",
            border_style="green",
        )
    )


@app.command()
def ask(
    question: str = typer.Argument(..., help="Multi-hop question to ask MEM via frozen EM"),
    adapter: Path = typer.Option(
        Path("artifacts/adapters/demo"), "--adapter", help="Path to MEM adapter directory"
    ),
    adapters_dir: Path | None = typer.Option(
        None, "--adapters-dir", help="Directory of multiple MEM cartridges for auto-routing"
    ),
    trace: bool = typer.Option(False, "--trace", help="Display 3-stage interrogation trace"),
    adversarial: bool = typer.Option(
        False, "--adversarial", help="Run adversarial corroboration trap probes"
    ),
    depth: Literal["fast", "standard", "deep"] = typer.Option(
        "standard", "--depth", help="Interrogation depth: fast, standard, or deep"
    ),
    local: bool = typer.Option(
        False, "--local", help="Use local Apple Silicon MLX/Torch model for EM"
    ),
    force_memory: bool = typer.Option(
        False, "--force-memory", help="Bypass preflight unified-memory guardrail"
    ),
) -> None:
    """Interrogate MEM through the frozen Executive Model over the 3-stage protocol."""
    settings = get_settings()
    base_url, _, _ = _effective_em_config(settings, local=local)
    if base_url.strip().lower() == "local":
        _guard_memory("ask --local", estimated_gb=5.0, force_memory=force_memory)
    engine = _build_engine(adapter, local=local, adapters_dir=adapters_dir)
    result = _run_with_connection_hint(
        engine.interrogate(question, adversarial=adversarial, depth=depth),
        base_url=base_url,
    )
    if trace:
        _render_trace(result)
    console.print(Panel(result.answer, title="Engram Answer", border_style="green"))


@app.command()
def serve(
    adapter: Path = typer.Option(
        Path("artifacts/adapters/demo"), "--adapter", help="Path to MEM adapter directory"
    ),
    adapters_dir: Path | None = typer.Option(
        None, "--adapters-dir", help="Directory of multiple MEM cartridges for hot-swappable routing"
    ),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host"),
    port: int = typer.Option(8000, "--port", help="Bind port"),
    local: bool = typer.Option(
        False, "--local", help="Use local Apple Silicon MLX/Torch model for EM"
    ),
) -> None:
    """Start the OpenAI-compatible FastAPI server for engram-lm."""
    engine = _build_engine(adapter, local=local, adapters_dir=adapters_dir)
    fastapi_app = create_app(engine)
    uvicorn.run(fastapi_app, host=host, port=port)


@app.command()
def pack(
    adapter_dir: Path = typer.Argument(..., help="Trained MEM adapter directory to pack"),
    out: Path = typer.Option(
        Path("cartridge.engram"), "--out", help="Output .engram archive path"
    ),
) -> None:
    """Export a trained MEM adapter into a portable, checksum-verified `.engram` archive."""
    archive = pack_cartridge(adapter_dir=adapter_dir, out_file=out)
    console.print(
        Panel(
            f"Packed cartridge: [bold]{archive}[/bold]\n"
            f"Source adapter: {adapter_dir}",
            title="Pack Complete",
            border_style="green",
        )
    )


@app.command()
def unpack(
    engram_file: Path = typer.Argument(..., help="Path to `.engram` archive"),
    out: Path | None = typer.Option(
        None, "--out", help="Destination adapter directory (defaults to artifacts/adapters/<name>)"
    ),
) -> None:
    """Verify checksums and import a portable `.engram` cartridge archive."""
    settings = get_settings()
    manifest = unpack_cartridge(
        engram_file=engram_file,
        out_dir=out,
        adapter_root=settings.mem_adapter_dir,
    )
    console.print(
        Panel(
            f"Unpacked cartridge: [bold]{manifest.name}[/bold] ({manifest.backend})\n"
            f"Base model: {manifest.base_model}\n"
            f"Destination: {manifest.adapter_dir}",
            title="Unpack Complete",
            border_style="green",
        )
    )


@app.command()
def merge(
    adapter_a: Path = typer.Argument(..., help="Path to first MEM adapter directory"),
    adapter_b: Path = typer.Argument(..., help="Path to second MEM adapter directory"),
    out: Path = typer.Option(
        Path("artifacts/adapters/merged"), "--out", help="Output merged adapter directory"
    ),
    method: MergeMethod = typer.Option("linear", "--method", help="Merge method: linear or slerp"),
    alpha: float = typer.Option(0.5, "--alpha", help="Blend weight for adapter_b (0.0 to 1.0)"),
) -> None:
    """Merge two trained MEM LoRA adapters sharing the same base model."""
    manifest = merge_adapters(
        adapter_a=adapter_a,
        adapter_b=adapter_b,
        out_dir=out,
        method=method,
        alpha=alpha,
    )
    console.print(
        Panel(
            f"Merged adapter: [bold]{manifest.name}[/bold] ({method}, alpha={alpha})\n"
            f"Base model: {manifest.base_model}\n"
            f"Combined train samples: {manifest.train_samples}\n"
            f"Saved to: {manifest.adapter_dir}/manifest.json",
            title="Adapter Merge Complete",
            border_style="green",
        )
    )


@app.command()
def push(
    adapter_dir: Path = typer.Argument(..., help="Trained MEM adapter directory to upload"),
    repo_id: str = typer.Option(..., "--repo-id", help="Hugging Face repo ID (user/repo)"),
    token: str | None = typer.Option(None, "--token", help="Optional Hugging Face API token"),
    private: bool = typer.Option(False, "--private", help="Create a private Hugging Face repo"),
) -> None:
    """Generate a model card and push a MEM cartridge to Hugging Face Hub."""
    url = push_cartridge(adapter_dir=adapter_dir, repo_id=repo_id, token=token, private=private)
    console.print(
        Panel(
            f"Pushed cartridge to: [bold]{url}[/bold]\n"
            f"Model card generated at: {adapter_dir / 'README.md'}",
            title="Hub Push Complete",
            border_style="green",
        )
    )


@app.command()
def pull(
    repo_id: str = typer.Argument(..., help="Hugging Face repo ID (user/repo)"),
    out: Path | None = typer.Option(
        None, "--out", help="Destination adapter directory (defaults to artifacts/adapters/<name>)"
    ),
    token: str | None = typer.Option(None, "--token", help="Optional Hugging Face API token"),
) -> None:
    """Pull a MEM cartridge from Hugging Face Hub."""
    settings = get_settings()
    manifest = pull_cartridge(
        repo_id=repo_id,
        out_dir=out,
        adapter_root=settings.mem_adapter_dir,
        token=token,
    )
    console.print(
        Panel(
            f"Pulled cartridge: [bold]{manifest.name}[/bold] ({manifest.backend})\n"
            f"Base model: {manifest.base_model}\n"
            f"Saved to: {manifest.adapter_dir}",
            title="Hub Pull Complete",
            border_style="green",
        )
    )


@app.command()
def inspect(
    engram_file: Path = typer.Argument(..., help="Path to `.engram` archive to inspect"),
) -> None:
    """Inspect a `.engram` cartridge's manifest and checksums without loading model weights."""
    info = inspect_cartridge(engram_file)
    status = "[green]VALID[/green]" if info.checksums_valid else "[red]CORRUPT[/red]"
    files_str = "\n".join(f"  - {name}: {size} bytes" for name, size in sorted(info.files.items()))
    console.print(
        Panel(
            f"Name: [bold]{info.manifest.name}[/bold] (schema v{info.manifest.schema_version})\n"
            f"Base model: {info.manifest.base_model} ({info.manifest.backend})\n"
            f"LoRA: r={info.manifest.lora_rank}, alpha={info.manifest.lora_alpha}, "
            f"samples={info.manifest.train_samples}\n"
            f"Indexed files: {info.indexed_files_count} | Checksums: {status}\n"
            f"Files:\n{files_str}",
            title="Cartridge Inspection",
            border_style="cyan",
        )
    )


@app.command()
def sync(
    corpus_dir: Path = typer.Argument(..., help="Corpus directory to incrementally sync"),
    adapter: Path = typer.Option(
        Path("artifacts/adapters/demo"), "--adapter", help="Existing MEM adapter directory"
    ),
    local: bool = typer.Option(
        False, "--local", help="Use local Apple Silicon MLX/Torch model for synthesis"
    ),
    delta_iters: int = typer.Option(80, "--iters", help="MLX delta training iterations"),
    alpha: float | None = typer.Option(
        None, "--alpha", help="Optional SLERP merge weight (defaults to sample-proportional alpha)"
    ),
    force_memory: bool = typer.Option(
        False, "--force-memory", help="Bypass preflight unified-memory guardrail"
    ),
) -> None:
    """Incrementally update an existing MEM adapter from newly added or modified files."""
    manifest_path = adapter / "manifest.json"
    if not manifest_path.exists():
        console.print(f"[red]Adapter manifest not found:[/red] {manifest_path}")
        raise typer.Exit(code=1)

    state_path = adapter / "corpus_state.json"
    diff = scan_corpus_changes(corpus_dir, state_path)
    if diff.removed:
        console.print(
            f"[yellow]Warning:[/yellow] {len(diff.removed)} file(s) were removed from {corpus_dir}. "
            "Parametric LoRA weights retain prior facts until a clean re-ingest."
        )
    if not diff.has_changes:
        if diff.removed:
            save_corpus_state(state_path, diff.current_hashes)
        console.print(
            Panel(
                f"Corpus is already up to date ({len(diff.unchanged)} unchanged files).",
                title="Sync Up To Date",
                border_style="green",
            )
        )
        return

    manifest = AdapterManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    settings = get_settings()
    base_url = "local" if local else settings.effective_synth_base_url
    if base_url.strip().lower() == "local":
        _guard_memory("sync --local", estimated_gb=4.5, force_memory=force_memory)
    raw_model = settings.effective_synth_model
    model = _resolve_local_model(raw_model) if base_url.strip().lower() == "local" else raw_model

    delta_data_dir = adapter / ".sync_delta_data"
    delta_adapter_root = adapter / ".sync_delta_adapters"
    staged_dir = adapter / ".sync_staged"
    try:
        console.print(
            f"[cyan]Detected {len(diff.added_or_modified)} new/modified file(s). "
            f"Synthesizing delta QA pairs...[/cyan]"
        )
        synthesizer = ReflectionSynthesizer.from_config(
            base_url=base_url,
            api_key=settings.effective_synth_api_key,
            model=model,
        )
        delta_res = _run_with_connection_hint(
            synthesizer.run(
                corpus_dir=corpus_dir,
                out_path=delta_data_dir,
                only_files=set(diff.added_or_modified),
            ),
            base_url=base_url,
        )
        # Release synthesis model before loading MEM training weights
        clear_local_model_cache()

        console.print(f"[cyan]Training delta adapter ({manifest.backend})...[/cyan]")
        if manifest.backend == "mlx":
            train_mlx_lora(
                data_path=delta_data_dir,
                base_model=manifest.base_model,
                adapter_name="delta",
                output_root=delta_adapter_root,
                lora_rank=manifest.lora_rank,
                lora_alpha=manifest.lora_alpha,
                iters=delta_iters,
            )
        else:
            train_torch_lora(
                data_path=delta_data_dir,
                base_model=manifest.base_model,
                adapter_name="delta",
                output_root=delta_adapter_root,
                lora_rank=manifest.lora_rank,
                lora_alpha=manifest.lora_alpha,
                epochs=1,
            )

        effective_alpha = (
            alpha
            if alpha is not None
            else compute_proportional_alpha(manifest.train_samples, delta_res.train_count)
        )
        # Stage merge into temp dir first so interruptions never corrupt the live adapter
        staged_manifest = merge_adapters(
            adapter_a=adapter,
            adapter_b=delta_adapter_root / "delta",
            out_dir=staged_dir,
            method="slerp",
            alpha=effective_alpha,
        )
        for item in staged_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, adapter / item.name)
        updated_manifest = staged_manifest.model_copy(
            update={"name": manifest.name, "adapter_dir": str(adapter)}
        )
        (adapter / "manifest.json").write_text(
            updated_manifest.model_dump_json(indent=2), encoding="utf-8"
        )
        save_corpus_state(state_path, diff.current_hashes)
        console.print(
            Panel(
                f"Synced {len(diff.added_or_modified)} file(s) into [bold]{adapter}[/bold]\n"
                f"Merged via SLERP (alpha={effective_alpha}) | "
                f"Total train samples: {updated_manifest.train_samples}",
                title="Incremental Sync Complete",
                border_style="green",
            )
        )
    finally:
        shutil.rmtree(delta_data_dir, ignore_errors=True)
        shutil.rmtree(delta_adapter_root, ignore_errors=True)
        shutil.rmtree(staged_dir, ignore_errors=True)


@app.command("eval")
def eval_cmd(
    corpus_dir: Path = typer.Option(
        Path("examples/sample_corpus"), "--corpus", help="Corpus directory to benchmark"
    ),
    adapter: Path | None = typer.Option(
        None, "--adapter", help="Optional MEM adapter directory for live evaluation"
    ),
    suite: Path | None = typer.Option(
        None, "--suite", help="Optional held-out EvalSuite JSON file for comparative benchmark"
    ),
    train_data: Path | None = typer.Option(
        None, "--train-data", help="Optional train.jsonl path to check for benchmark leakage"
    ),
    report_out: Path | None = typer.Option(
        None, "--report-out", help="Optional JSON path to save BenchmarkReport"
    ),
    local: bool = typer.Option(
        False, "--local", help="Use local Apple Silicon MLX/Torch model for EM"
    ),
    real_corpus: bool = typer.Option(
        False, "--real-corpus", "--real-docs", help="Evaluate on src/engram/ real codebase cases"
    ),
    verbose: bool = typer.Option(
        False, "--verbose", help="Print per-question diagnostics table"
    ),
    force_memory: bool = typer.Option(
        False, "--force-memory", help="Bypass preflight unified-memory guardrail"
    ),
    rag_reader: Literal["auto", "none", "mlx", "openai"] = typer.Option(
        "auto",
        "--rag-reader",
        help="Track B answering backend for RAG baselines: auto, none (Track A only), mlx, or openai",
    ),
    rag_model: str | None = typer.Option(
        None,
        "--rag-model",
        help="Model ID for Track B RAG reader (defaults to Qwen/Qwen2.5-3B-Instruct for mlx, EM_MODEL for openai)",
    ),
    grade_mode: GradeMode = typer.Option(
        "normalized",
        "--grade-mode",
        help="Answer grading mode for Track B/C: normalized, exact, or safe",
    ),
) -> None:
    """Run distractor-noise or comparative 4-method benchmark."""
    settings = get_settings()
    base_url, _, em_model = _effective_em_config(settings, local=local)
    has_adapter = adapter is not None and adapter.exists()
    shared_handle = (
        _resolve_shared_handle(adapter, base_url, em_model)
        if adapter is not None and has_adapter
        else None
    )
    if has_adapter:
        if shared_handle is not None:
            est_gb = 7.0
        else:
            est_gb = 9.0 if (base_url.strip().lower() == "local" or rag_reader == "mlx") else 2.5
        _guard_memory("eval", estimated_gb=est_gb, force_memory=force_memory)
    elif rag_reader == "mlx":
        _guard_memory("eval --rag-reader mlx", estimated_gb=6.5, force_memory=force_memory)

    target_corpus = (
        Path("src/engram")
        if real_corpus and corpus_dir == Path("examples/sample_corpus")
        else corpus_dir
    )
    engine = _build_engine(adapter, local=local) if adapter is not None and has_adapter else None

    if suite is not None:
        eval_suite = EvalSuite.from_json(suite)

        async def _engram_fn(q: str) -> str:
            assert engine is not None
            try:
                return (await engine.interrogate(q)).answer
            except Exception as exc:  # noqa: BLE001
                return f"[ERROR] {type(exc).__name__}: {exc}"

        rag_runner = None
        rag_backend_label: str | None = None
        rag_model_label: str | None = None
        if rag_reader == "mlx":
            rag_backend_label = "mlx"
            rag_model_label = rag_model or "Qwen/Qwen2.5-3B-Instruct"
            rag_shared = (
                shared_handle
                if shared_handle is not None and rag_model_label == shared_handle.base_model
                else None
            )
            if rag_shared is not None:
                rag_client: Any = LocalChatClient(
                    model=rag_model_label,
                    backend="mlx",
                    max_tokens=256,
                    shared_handle=rag_shared,
                )
            else:
                rag_client = LocalChatClient(
                    model=rag_model_label, backend="mlx", max_tokens=256
                )
            rag_runner = make_openai_rag_runner(
                rag_client,
                rag_model_label,
                temperature=0.0,
                max_tokens=256,
                timeout_s=45.0,
            )
        elif rag_reader == "openai":
            rag_backend_label = "openai"
            rag_model_label = rag_model or settings.em_model
            rag_client = AsyncOpenAI(
                base_url=settings.em_base_url, api_key=settings.em_api_key
            )
            rag_runner = make_openai_rag_runner(
                rag_client,
                rag_model_label,
                temperature=0.0,
                max_tokens=256,
                timeout_s=45.0,
            )
        elif rag_reader == "auto" and engine is not None:
            rag_backend_label = "mlx" if base_url.strip().lower() == "local" else "openai"
            rag_model_label = engine._em_model  # noqa: SLF001
            rag_runner = make_openai_rag_runner(
                engine._em_client,  # noqa: SLF001
                rag_model_label,
                temperature=0.0,
                max_tokens=256,
                timeout_s=45.0,
            )

        valid_data = (
            train_data.with_name("valid.jsonl")
            if train_data is not None and train_data.with_name("valid.jsonl").exists()
            else None
        )

        report = _run_with_connection_hint(
            run_comparative_benchmark(
                suite=eval_suite,
                corpus_dir=target_corpus,
                engram_runner=_engram_fn if engine is not None else None,
                rag_runner=rag_runner,
                train_jsonl=train_data,
                valid_jsonl=valid_data,
                checkpoint_path=report_out,
                rag_reader_backend=rag_backend_label,
                rag_reader_model=rag_model_label,
                rag_temperature=0.0,
                rag_max_tokens=256,
                rag_timeout_s=45.0,
                engram_adapter=str(adapter) if engine is not None else None,
                grade_mode=grade_mode,
            ),
            base_url=base_url,
        )
        if report_out is not None:
            report_out.parent.mkdir(parents=True, exist_ok=True)
            report_out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        console.print_json(report.model_dump_json(indent=2))
        return

    cases = REAL_CORPUS_BENCHMARK_CASES if real_corpus else None
    _run_with_connection_hint(
        run_noise_benchmark(
            corpus_dir=target_corpus,
            engine=engine,
            cases=cases,
            verbose=verbose,
            console=console,
        ),
        base_url=base_url,
    )


if __name__ == "__main__":
    app()
