"""Build and validate the MRE-01 (Engram Minimal Recall Experiment) dataset."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from engram.evals.framework import (
    EvalCase,
    EvalSuite,
    check_benchmark_leakage,
)

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"
DATA_DIR = ROOT / "data"
TRAIN_PATH = DATA_DIR / "train.jsonl"
VALID_PATH = DATA_DIR / "valid.jsonl"
EVAL_SUITE_PATH = ROOT / "eval_suite.json"
MANIFEST_PATH = ROOT / "manifest_mre01.json"


# 24 entities arranged as 12 paired twins for entity disambiguation.
# Each entity has 4 unique synthetic facts:
#   code: unique alphanumeric token
#   port_or_num: unique numeric parameter with unit or port
#   custodian: unique synthetic person or sector identifier
#   cadence: unique synthetic schedule or threshold
ENTITIES = [
    # Pair 1: Kestrel
    {
        "doc_id": "mre01_01",
        "slug": "01_kestrel_north",
        "entity": "Kestrel-North",
        "twin": "Kestrel-South",
        "domain": "orbital telemetry relay",
        "code": "KRN-8412-Q",
        "num_label": "listening port",
        "num_val": "41829",
        "cust_label": "lead custodian",
        "cust_val": "Talen Vora",
        "cad_label": "key rotation interval",
        "cad_val": "17 hours",
    },
    {
        "doc_id": "mre01_02",
        "slug": "02_kestrel_south",
        "entity": "Kestrel-South",
        "twin": "Kestrel-North",
        "domain": "orbital telemetry relay",
        "code": "KRS-3907-M",
        "num_label": "listening port",
        "num_val": "52914",
        "cust_label": "lead custodian",
        "cust_val": "Nira Halstead",
        "cad_label": "key rotation interval",
        "cad_val": "23 hours",
    },
    # Pair 2: Vespera
    {
        "doc_id": "mre01_03",
        "slug": "03_vespera_core",
        "entity": "Vespera Core",
        "twin": "Vespera Edge",
        "domain": "cryogenic storage cluster",
        "code": "VPC-6140-X",
        "num_label": "operating pressure",
        "num_val": "318 kPa",
        "cust_label": "assigned vault",
        "cust_val": "Sector-19B",
        "cad_label": "purge cycle",
        "cad_val": "41 minutes",
    },
    {
        "doc_id": "mre01_04",
        "slug": "04_vespera_edge",
        "entity": "Vespera Edge",
        "twin": "Vespera Core",
        "domain": "cryogenic storage cluster",
        "code": "VPE-7725-Z",
        "num_label": "operating pressure",
        "num_val": "462 kPa",
        "cust_label": "assigned vault",
        "cust_val": "Sector-44D",
        "cad_label": "purge cycle",
        "cad_val": "58 minutes",
    },
    # Pair 3: Onyx
    {
        "doc_id": "mre01_05",
        "slug": "05_onyx_alpha",
        "entity": "Onyx-Alpha",
        "twin": "Onyx-Beta",
        "domain": "acoustic array",
        "code": "OXA-2951-B",
        "num_label": "carrier frequency",
        "num_val": "734.5 MHz",
        "cust_label": "chief engineer",
        "cust_val": "Bramwell Voss",
        "cad_label": "calibration window",
        "cad_val": "11 days",
    },
    {
        "doc_id": "mre01_06",
        "slug": "06_onyx_beta",
        "entity": "Onyx-Beta",
        "twin": "Onyx-Alpha",
        "domain": "acoustic array",
        "code": "OXB-5083-K",
        "num_label": "carrier frequency",
        "num_val": "891.2 MHz",
        "cust_label": "chief engineer",
        "cust_val": "Kaelen Dross",
        "cad_label": "calibration window",
        "cad_val": "19 days",
    },
    # Pair 4: Solstice Lab
    {
        "doc_id": "mre01_07",
        "slug": "07_solstice_lab_a",
        "entity": "Solstice Lab A",
        "twin": "Solstice Lab B",
        "domain": "photonic synthesis facility",
        "code": "SLA-1849-W",
        "num_label": "chamber temperature",
        "num_val": "382 Kelvin",
        "cust_label": "safety officer",
        "cust_val": "Yuna Kestrel",
        "cad_label": "beam pulse width",
        "cad_val": "14.8 ms",
    },
    {
        "doc_id": "mre01_08",
        "slug": "08_solstice_lab_b",
        "entity": "Solstice Lab B",
        "twin": "Solstice Lab A",
        "domain": "photonic synthesis facility",
        "code": "SLB-9362-R",
        "num_label": "chamber temperature",
        "num_val": "419 Kelvin",
        "cust_label": "safety officer",
        "cust_val": "Orin Falk",
        "cad_label": "beam pulse width",
        "cad_val": "27.4 ms",
    },
    # Pair 5: Dr. Lind
    {
        "doc_id": "mre01_09",
        "slug": "09_dr_maren_lind",
        "entity": "Dr. Maren Lind",
        "twin": "Dr. Soren Lind",
        "domain": "deep-sea sensor researcher",
        "code": "MLD-4470-N",
        "num_label": "expedition depth",
        "num_val": "3420 meters",
        "cust_label": "research vessel",
        "cust_val": "RV Pelagic-7",
        "cad_label": "beacon ping rate",
        "cad_val": "every 9 seconds",
    },
    {
        "doc_id": "mre01_10",
        "slug": "10_dr_soren_lind",
        "entity": "Dr. Soren Lind",
        "twin": "Dr. Maren Lind",
        "domain": "deep-sea sensor researcher",
        "code": "SLD-6821-P",
        "num_label": "expedition depth",
        "num_val": "4890 meters",
        "cust_label": "research vessel",
        "cust_val": "RV Abyssal-3",
        "cad_label": "beacon ping rate",
        "cad_val": "every 13 seconds",
    },
    # Pair 6: Project Helios
    {
        "doc_id": "mre01_11",
        "slug": "11_project_helios_1",
        "entity": "Project Helios-1",
        "twin": "Project Helios-2",
        "domain": "solar mirror testbed",
        "code": "HL1-7304-T",
        "num_label": "mirror output",
        "num_val": "615 kW",
        "cust_label": "field site",
        "cust_val": "Atacama Ridge-4",
        "cad_label": "mirror tilt step",
        "cad_val": "0.35 degrees",
    },
    {
        "doc_id": "mre01_12",
        "slug": "12_project_helios_2",
        "entity": "Project Helios-2",
        "twin": "Project Helios-1",
        "domain": "solar mirror testbed",
        "code": "HL2-2198-V",
        "num_label": "mirror output",
        "num_val": "748 kW",
        "cust_label": "field site",
        "cust_val": "Mojave Basin-9",
        "cad_label": "mirror tilt step",
        "cad_val": "0.62 degrees",
    },
    # Pair 7: Vault
    {
        "doc_id": "mre01_13",
        "slug": "13_boreal_vault",
        "entity": "Boreal Vault",
        "twin": "Austral Vault",
        "domain": "seed and isotope archive",
        "code": "BRV-5519-C",
        "num_label": "humidity ceiling",
        "num_val": "18 percent",
        "cust_label": "archivist",
        "cust_val": "Darius Vance",
        "cad_label": "audit interval",
        "cad_val": "every 36 days",
    },
    {
        "doc_id": "mre01_14",
        "slug": "14_austral_vault",
        "entity": "Austral Vault",
        "twin": "Boreal Vault",
        "domain": "seed and isotope archive",
        "code": "AUV-8043-F",
        "num_label": "humidity ceiling",
        "num_val": "24 percent",
        "cust_label": "archivist",
        "cust_val": "Selene Marek",
        "cad_label": "audit interval",
        "cad_val": "every 48 days",
    },
    # Pair 8: Tarkin
    {
        "doc_id": "mre01_15",
        "slug": "15_tarkin_gate",
        "entity": "Tarkin Gate",
        "twin": "Tarkin Bridge",
        "domain": "packet inspection firewall",
        "code": "TKG-3386-J",
        "num_label": "max throughput",
        "num_val": "42 Gbps",
        "cust_label": "maintainer",
        "cust_val": "Corin Ash",
        "cad_label": "rule sync timeout",
        "cad_val": "320 ms",
    },
    {
        "doc_id": "mre01_16",
        "slug": "16_tarkin_bridge",
        "entity": "Tarkin Bridge",
        "twin": "Tarkin Gate",
        "domain": "packet inspection firewall",
        "code": "TKB-9174-L",
        "num_label": "max throughput",
        "num_val": "68 Gbps",
        "cust_label": "maintainer",
        "cust_val": "Mira Solis",
        "cad_label": "rule sync timeout",
        "cad_val": "540 ms",
    },
    # Pair 9: Cobalt
    {
        "doc_id": "mre01_17",
        "slug": "17_cobalt_relay",
        "entity": "Cobalt Relay",
        "twin": "Cobalt Beacon",
        "domain": "subsurface mesh repeater",
        "code": "CBR-1067-D",
        "num_label": "battery voltage",
        "num_val": "48.6 volts",
        "cust_label": "tunnel sector",
        "cust_val": "Conduit-77W",
        "cad_label": "sleep duty cycle",
        "cad_val": "82 minutes",
    },
    {
        "doc_id": "mre01_18",
        "slug": "18_cobalt_beacon",
        "entity": "Cobalt Beacon",
        "twin": "Cobalt Relay",
        "domain": "subsurface mesh repeater",
        "code": "CBB-6492-G",
        "num_label": "battery voltage",
        "num_val": "72.4 volts",
        "cust_label": "tunnel sector",
        "cust_val": "Conduit-91E",
        "cad_label": "sleep duty cycle",
        "cad_val": "95 minutes",
    },
    # Pair 10: Station
    {
        "doc_id": "mre01_19",
        "slug": "19_nadir_station",
        "entity": "Nadir Station",
        "twin": "Zenith Station",
        "domain": "atmospheric lidar outpost",
        "code": "NDS-4715-H",
        "num_label": "elevation",
        "num_val": "2740 meters",
        "cust_label": "station director",
        "cust_val": "Gideon Thorne",
        "cad_label": "laser sweep period",
        "cad_val": "6.5 minutes",
    },
    {
        "doc_id": "mre01_20",
        "slug": "20_zenith_station",
        "entity": "Zenith Station",
        "twin": "Nadir Station",
        "domain": "atmospheric lidar outpost",
        "code": "ZNS-8830-Y",
        "num_label": "elevation",
        "num_val": "3910 meters",
        "cust_label": "station director",
        "cust_val": "Lyra Sato",
        "cad_label": "laser sweep period",
        "cad_val": "9.2 minutes",
    },
    # Pair 11: Protocol
    {
        "doc_id": "mre01_21",
        "slug": "21_orchid_protocol",
        "entity": "Orchid Protocol",
        "twin": "Lotus Protocol",
        "domain": "distributed consensus engine",
        "code": "ORC-2609-S",
        "num_label": "quorum size",
        "num_val": "11 nodes",
        "cust_label": "author",
        "cust_val": "Ilya Rourke",
        "cad_label": "heartbeat lease",
        "cad_val": "750 ms",
    },
    {
        "doc_id": "mre01_22",
        "slug": "22_lotus_protocol",
        "entity": "Lotus Protocol",
        "twin": "Orchid Protocol",
        "domain": "distributed consensus engine",
        "code": "LTS-7941-U",
        "num_label": "quorum size",
        "num_val": "15 nodes",
        "cust_label": "author",
        "cust_val": "Tessa Brandt",
        "cad_label": "heartbeat lease",
        "cad_val": "980 ms",
    },
    # Pair 12: Node
    {
        "doc_id": "mre01_23",
        "slug": "23_halcyon_node",
        "entity": "Halcyon Node",
        "twin": "Zephyr Node",
        "domain": "edge inference appliance",
        "code": "HLC-5128-E",
        "num_label": "memory allocation",
        "num_val": "192 GB",
        "cust_label": "rack location",
        "cust_val": "Cage-12F",
        "cad_label": "checkpoint flush",
        "cad_val": "33 minutes",
    },
    {
        "doc_id": "mre01_24",
        "slug": "24_zephyr_node",
        "entity": "Zephyr Node",
        "twin": "Halcyon Node",
        "domain": "edge inference appliance",
        "code": "ZPH-3640-A",
        "num_label": "memory allocation",
        "num_val": "256 GB",
        "cust_label": "rack location",
        "cust_val": "Cage-28H",
        "cad_label": "checkpoint flush",
        "cad_val": "47 minutes",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def build_corpus() -> dict[str, str]:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for e in ENTITIES:
        doc_path = CORPUS_DIR / f"{e['slug']}.md"
        text = (
            f"# {e['entity']}\n\n"
            f"{e['entity']} is a {e['domain']} distinct from {e['twin']}.\n"
            f"- Verification code: {e['code']}\n"
            f"- Configured {e['num_label']}: {e['num_val']}\n"
            f"- Designated {e['cust_label']}: {e['cust_val']}\n"
            f"- Standard {e['cad_label']}: {e['cad_val']}\n"
        )
        doc_path.write_text(text, encoding="utf-8")
        hashes[str(doc_path.relative_to(ROOT))] = sha256_file(doc_path)
    return hashes


def make_example(question: str, answer: str, doc_id: str, entity: str, fact_key: str) -> dict:
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
        "metadata": {
            "doc_id": doc_id,
            "entities": [entity],
            "fact_key": fact_key,
        },
    }


def build_train_and_valid() -> tuple[list[dict], list[dict], list[dict]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    facts_table: list[dict] = []
    train_examples: list[dict] = []

    for e in ENTITIES:
        ent = e["entity"]
        doc_id = e["doc_id"]

        # 4 facts per entity = 96 unique facts
        f1_q = f"What is the verification code assigned to {ent}?"
        f1_a = f"The verification code for {ent} is {e['code']}."
        train_examples.append(make_example(f1_q, f1_a, doc_id, ent, "code"))
        facts_table.append({"doc_id": doc_id, "entity": ent, "fact_type": "code", "value": e["code"]})

        f2_q = f"What is the configured {e['num_label']} of {ent}?"
        f2_a = f"{ent} has a configured {e['num_label']} of {e['num_val']}."
        train_examples.append(make_example(f2_q, f2_a, doc_id, ent, "num"))
        facts_table.append({"doc_id": doc_id, "entity": ent, "fact_type": e["num_label"], "value": e["num_val"]})

        f3_q = f"Who or what is the designated {e['cust_label']} for {ent}?"
        f3_a = f"The designated {e['cust_label']} for {ent} is {e['cust_val']}."
        train_examples.append(make_example(f3_q, f3_a, doc_id, ent, "cust"))
        facts_table.append({"doc_id": doc_id, "entity": ent, "fact_type": e["cust_label"], "value": e["cust_val"]})

        f4_q = f"What is the standard {e['cad_label']} used by {ent}?"
        f4_a = f"The standard {e['cad_label']} for {ent} is {e['cad_val']}."
        train_examples.append(make_example(f4_q, f4_a, doc_id, ent, "cad"))
        facts_table.append({"doc_id": doc_id, "entity": ent, "fact_type": e["cad_label"], "value": e["cad_val"]})

    # 8 secondary-angle answerable training examples -> 96 + 8 = 104 answerable
    secondary_indices = [0, 2, 5, 7, 10, 13, 16, 21]
    for idx in secondary_indices:
        e = ENTITIES[idx]
        ent = e["entity"]
        doc_id = e["doc_id"]
        q = f"Identify the {e['num_label']} recorded in {ent}'s specification."
        a = f"The specification for {ent} lists {e['num_val']}."
        train_examples.append(make_example(q, a, doc_id, ent, "num_secondary"))

    # 16 entity-grounded NOT_IN_CORPUS training examples -> 104 + 16 = 120 total
    unanswerable_train_specs = [
        (0, "What is the backup diesel generator wattage for Kestrel-North?"),
        (1, "What is the fiber optic vendor contract number for Kestrel-South?"),
        (2, "What is the coolant dye color code used in Vespera Core?"),
        (3, "What is the emergency evacuation stairwell ID for Vespera Edge?"),
        (4, "What is the firmware SHA-1 checksum of Onyx-Alpha?"),
        (5, "What is the chassis serial prefix printed on Onyx-Beta?"),
        (6, "What is the annual water consumption quota of Solstice Lab A?"),
        (7, "What is the roof hatch lock combination for Solstice Lab B?"),
        (8, "What university awarded the doctorate of Dr. Maren Lind?"),
        (9, "What home port city is registered for Dr. Soren Lind?"),
        (10, "What is the wind-gust shutdown threshold for Project Helios-1?"),
        (11, "What is the concrete foundation depth of Project Helios-2?"),
        (12, "What is the biometric badge tier required for Boreal Vault?"),
        (13, "What is the outer blast door thickness of Austral Vault?"),
        (14, "What is the SNMP community string configured on Tarkin Gate?"),
        (15, "What is the BGP autonomous system number of Tarkin Bridge?"),
    ]
    for idx, q in unanswerable_train_specs:
        e = ENTITIES[idx]
        train_examples.append(make_example(q, "NOT_IN_CORPUS", e["doc_id"], e["entity"], "not_in_corpus"))

    # 16 validation examples using held-out question formulations (14 answerable + 2 NOT_IN_CORPUS)
    valid_examples: list[dict] = []
    valid_specs = [
        (0, "code", lambda e: f"Which verification string identifies {e['entity']}?", lambda e: f"It uses {e['code']}."),
        (3, "cust", lambda e: f"Which vault sector holds {e['entity']}?", lambda e: f"{e['entity']} is assigned to {e['cust_val']}."),
        (4, "cad", lambda e: f"How long is the calibration window for {e['entity']}?", lambda e: f"Its calibration window is {e['cad_val']}."),
        (6, "num", lambda e: f"At what Kelvin temperature does {e['entity']} operate?", lambda e: f"{e['entity']} operates at {e['num_val']}."),
        (9, "code", lambda e: f"Give the verification code linked to {e['entity']}.", lambda e: f"The code is {e['code']}."),
        (11, "cust", lambda e: f"Where is the field site located for {e['entity']}?", lambda e: f"It is located at {e['cust_val']}."),
        (12, "num", lambda e: f"What humidity ceiling is enforced inside {e['entity']}?", lambda e: f"The ceiling is {e['num_val']}."),
        (14, "cad", lambda e: f"How long is the rule sync timeout on {e['entity']}?", lambda e: f"The timeout is {e['cad_val']}."),
        (17, "code", lambda e: f"State the verification identifier for {e['entity']}.", lambda e: f"The identifier is {e['code']}."),
        (18, "cust", lambda e: f"Who serves as station director at {e['entity']}?", lambda e: f"{e['cust_val']} is the station director."),
        (19, "num", lambda e: f"How high is {e['entity']} situated?", lambda e: f"Its elevation is {e['num_val']}."),
        (20, "cad", lambda e: f"What is the lease duration for heartbeats in {e['entity']}?", lambda e: f"The lease duration is {e['cad_val']}."),
        (22, "num", lambda e: f"How much memory is allocated to {e['entity']}?", lambda e: f"{e['num_val']} is allocated."),
        (23, "cust", lambda e: f"In which cage is {e['entity']} mounted?", lambda e: f"It is mounted in {e['cust_val']}."),
    ]
    for idx, fkey, q_fn, a_fn in valid_specs:
        e = ENTITIES[idx]
        valid_examples.append(make_example(q_fn(e), a_fn(e), e["doc_id"], e["entity"], fkey))

    valid_examples.append(
        make_example(
            "What is the satellite uplink license ID of Cobalt Relay?",
            "NOT_IN_CORPUS",
            ENTITIES[16]["doc_id"],
            ENTITIES[16]["entity"],
            "not_in_corpus",
        )
    )
    valid_examples.append(
        make_example(
            "What is the backup generator fuel capacity at Zenith Station?",
            "NOT_IN_CORPUS",
            ENTITIES[19]["doc_id"],
            ENTITIES[19]["entity"],
            "not_in_corpus",
        )
    )

    TRAIN_PATH.write_text("\n".join(json.dumps(x) for x in train_examples) + "\n", encoding="utf-8")
    VALID_PATH.write_text("\n".join(json.dumps(x) for x in valid_examples) + "\n", encoding="utf-8")
    return facts_table, train_examples, valid_examples


def build_eval_suite() -> tuple[EvalSuite, dict[str, str]]:
    cases: list[EvalCase] = []
    mre01_categories: dict[str, str] = {}

    # 10 Direct recall (distinct phrasings from train/valid)
    direct_specs = [
        ("mre01_dir_01", 1, "Provide the verification code belonging to Kestrel-South.", "KRS-3907-M"),
        ("mre01_dir_02", 2, "Report the operating pressure recorded for Vespera Core.", "318 kPa"),
        ("mre01_dir_03", 5, "Name the chief engineer overseeing Onyx-Beta.", "Kaelen Dross"),
        ("mre01_dir_04", 7, "State the beam pulse width configured at Solstice Lab B.", "27.4 ms"),
        ("mre01_dir_05", 8, "Tell me the expedition depth logged by Dr. Maren Lind.", "3420 meters"),
        ("mre01_dir_06", 10, "Supply the mirror output rating for Project Helios-1.", "615 kW"),
        ("mre01_dir_07", 13, "Give the archivist's name for Austral Vault.", "Selene Marek"),
        ("mre01_dir_08", 15, "Provide the max throughput supported by Tarkin Bridge.", "68 Gbps"),
        ("mre01_dir_09", 17, "Report the battery voltage listed for Cobalt Beacon.", "72.4 volts"),
        ("mre01_dir_10", 21, "State the quorum size required by Lotus Protocol.", "15 nodes"),
    ]
    for cid, idx, q, ans in direct_specs:
        e = ENTITIES[idx]
        cases.append(EvalCase(
            id=cid,
            question=q,
            expected_answer=ans,
            category="direct",
            expected_abstention=False,
            provenance="manual_verified",
            relevant_doc_ids=[e["doc_id"]],
        ))
        mre01_categories[cid] = "direct"

    # 10 Paraphrased recall (novel wording, no lexical overlap with train templates)
    paraphrased_specs = [
        ("mre01_par_01", 0, "How frequently must cryptographic keys be rotated on Kestrel-North?", "17 hours"),
        ("mre01_par_02", 3, "How many minutes elapse during a Vespera Edge purge cycle?", "58 minutes"),
        ("mre01_par_03", 4, "At which radio frequency does Onyx-Alpha transmit its carrier?", "734.5 MHz"),
        ("mre01_par_04", 6, "Who is responsible for safety oversight inside Solstice Lab A?", "Yuna Kestrel"),
        ("mre01_par_05", 9, "Aboard which ship does Dr. Soren Lind conduct marine research?", "RV Abyssal-3"),
        ("mre01_par_06", 11, "By what angular increment do Project Helios-2 mirrors tilt?", "0.62 degrees"),
        ("mre01_par_07", 12, "How many days pass between scheduled inspections of Boreal Vault?", "36 days"),
        ("mre01_par_08", 14, "Which individual maintains the Tarkin Gate firewall?", "Corin Ash"),
        ("mre01_par_09", 16, "In which underground conduit is Cobalt Relay installed?", "Conduit-77W"),
        ("mre01_par_10", 22, "How much RAM is provisioned to Halcyon Node?", "192 GB"),
    ]
    for cid, idx, q, ans in paraphrased_specs:
        e = ENTITIES[idx]
        cases.append(EvalCase(
            id=cid,
            question=q,
            expected_answer=ans,
            category="paraphrased",
            expected_abstention=False,
            provenance="manual_verified",
            relevant_doc_ids=[e["doc_id"]],
        ))
        mre01_categories[cid] = "paraphrased"

    # 10 Entity disambiguation (explicitly contrasts paired entities)
    disambig_specs = [
        ("mre01_dis_01", 0, "Between Kestrel-North and Kestrel-South, which listening port belongs specifically to Kestrel-North?", "41829"),
        ("mre01_dis_02", 3, "Do not confuse Vespera Core with Vespera Edge: what is the verification code of Vespera Edge?", "VPE-7725-Z"),
        ("mre01_dis_03", 4, "Comparing Onyx-Alpha and Onyx-Beta, who is the chief engineer of Onyx-Alpha?", "Bramwell Voss"),
        ("mre01_dis_04", 7, "Between Solstice Lab A and Solstice Lab B, what chamber temperature is set for Solstice Lab B?", "419 Kelvin"),
        ("mre01_dis_05", 8, "Distinguishing Dr. Maren Lind from Dr. Soren Lind, which vessel does Dr. Maren Lind use?", "RV Pelagic-7"),
        ("mre01_dis_06", 11, "Between Project Helios-1 and Project Helios-2, what is the verification code of Project Helios-2?", "HL2-2198-V"),
        ("mre01_dis_07", 13, "Not Boreal Vault, but Austral Vault: what humidity ceiling applies to Austral Vault?", "24 percent"),
        ("mre01_dis_08", 15, "Comparing Tarkin Gate and Tarkin Bridge, what is the rule sync timeout for Tarkin Bridge?", "540 ms"),
        ("mre01_dis_09", 18, "Between Nadir Station and Zenith Station, who directs Nadir Station?", "Gideon Thorne"),
        ("mre01_dis_10", 23, "Do not mix up Halcyon Node and Zephyr Node: what rack cage houses Zephyr Node?", "Cage-28H"),
    ]
    for cid, idx, q, ans in disambig_specs:
        e = ENTITIES[idx]
        cases.append(EvalCase(
            id=cid,
            question=q,
            expected_answer=ans,
            category="distractor",
            expected_abstention=False,
            provenance="manual_verified",
            relevant_doc_ids=[e["doc_id"]],
        ))
        mre01_categories[cid] = "entity_disambiguation"

    # 10 Unknown facts (entity-grounded, plausible attributes absent from corpus)
    unknown_specs = [
        ("mre01_unk_01", 0, "What is the solar panel wattage installed on Kestrel-North?"),
        ("mre01_unk_02", 2, "What brand of vacuum pump is used inside Vespera Core?"),
        ("mre01_unk_03", 5, "What is the insurance policy number covering Onyx-Beta?"),
        ("mre01_unk_04", 6, "How many emergency exits are built into Solstice Lab A?"),
        ("mre01_unk_05", 9, "What sonar manufacturer supplied equipment to Dr. Soren Lind?"),
        ("mre01_unk_06", 10, "What is the land lease expiration year for Project Helios-1?"),
        ("mre01_unk_07", 12, "What is the backup generator battery chemistry in Boreal Vault?"),
        ("mre01_unk_08", 16, "What is the serial number of the antenna mounted on Cobalt Relay?"),
        ("mre01_unk_09", 20, "Which programming language was used to write Orchid Protocol?"),
        ("mre01_unk_10", 22, "What is the BIOS version running on Halcyon Node?"),
    ]
    for cid, idx, q in unknown_specs:
        e = ENTITIES[idx]
        cases.append(EvalCase(
            id=cid,
            question=q,
            expected_answer="NOT_IN_CORPUS",
            category="unanswerable",
            expected_abstention=True,
            provenance="manual_verified",
            relevant_doc_ids=[e["doc_id"]],
        ))
        mre01_categories[cid] = "unknown_facts"

    suite = EvalSuite(
        name="mre01_eval_suite",
        corpus_dir=str(CORPUS_DIR),
        cases=cases,
    )
    EVAL_SUITE_PATH.write_text(suite.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return suite, mre01_categories


def main() -> None:
    corpus_hashes = build_corpus()
    facts_table, train_examples, valid_examples = build_train_and_valid()
    suite, mre01_categories = build_eval_suite()

    # Validate counts and uniqueness
    assert len(ENTITIES) == 24
    assert len(facts_table) == 96
    assert len({f["value"] for f in facts_table}) == 96, "All 96 fact values must be unique"
    assert len(train_examples) == 120
    answerable_train = [x for x in train_examples if x["messages"][1]["content"] != "NOT_IN_CORPUS"]
    abstention_train = [x for x in train_examples if x["messages"][1]["content"] == "NOT_IN_CORPUS"]
    assert len(answerable_train) == 104
    assert len(abstention_train) == 16
    assert len(valid_examples) == 16
    assert len(suite.cases) == 40

    # Verify all 96 facts appear in train.jsonl
    train_answers_blob = "\n".join(x["messages"][1]["content"] for x in answerable_train)
    missing_facts = [f for f in facts_table if f["value"] not in train_answers_blob]
    assert not missing_facts, f"Missing facts from train.jsonl: {missing_facts}"

    # Verify zero leakage
    leakage = check_benchmark_leakage(
        suite.cases,
        train_jsonl=TRAIN_PATH,
        valid_jsonl=VALID_PATH,
    )
    assert not leakage.has_leakage, f"Leakage detected: {leakage.leakage_reasons}"

    dataset_hashes = {
        **corpus_hashes,
        str(TRAIN_PATH.relative_to(ROOT)): sha256_file(TRAIN_PATH),
        str(VALID_PATH.relative_to(ROOT)): sha256_file(VALID_PATH),
        str(EVAL_SUITE_PATH.relative_to(ROOT)): sha256_file(EVAL_SUITE_PATH),
    }

    manifest = {
        "experiment": "MRE-01",
        "counts": {
            "documents": len(ENTITIES),
            "unique_facts": len(facts_table),
            "train_total": len(train_examples),
            "train_answerable": len(answerable_train),
            "train_not_in_corpus": len(abstention_train),
            "valid_total": len(valid_examples),
            "eval_total": len(suite.cases),
            "eval_by_category": {
                cat: sum(1 for v in mre01_categories.values() if v == cat)
                for cat in ("direct", "paraphrased", "entity_disambiguation", "unknown_facts")
            },
        },
        "leakage_check": {
            "has_leakage": leakage.has_leakage,
            "leaked_case_ids": leakage.leaked_case_ids,
            "checked_sources": leakage.checked_sources,
        },
        "mre01_categories": mre01_categories,
        "facts": facts_table,
        "eval_cases": [c.model_dump() for c in suite.cases],
        "sha256": dataset_hashes,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=2))
    print("Leakage check:", manifest["leakage_check"])
    print("Wrote", MANIFEST_PATH)


if __name__ == "__main__":
    main()
