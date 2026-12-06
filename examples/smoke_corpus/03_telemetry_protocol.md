# Talos-4 Telemetry Protocol

Talos-4 units stream real-time diagnostics over QUIC on UDP port 9443.
Every telemetry frame is authenticated with Ed25519 packet signatures and encrypted with XChaCha20-Poly1305.
