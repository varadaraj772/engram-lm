# High-Speed Bulk Import
The `IMPORT INTO` pipeline bypasses Raft during initial SSTable generation and ingests directly via `AddSSTable`.
Sustained bulk ingest reaches 1.2 GB/s on a 12-node staging cluster.

### Appendix Note 1
Operational Telemetry & Governance Context: All Borealis clusters emit structured OpenTelemetry spans every 15 seconds to the regional collector tier. Capacity planners review weekly p99 tail-latency histograms, compaction queue depths, WAL fsync durations, and cross-AZ egress budgets during Tuesday reliability reviews. Standard runbooks require dual-operator sign-off for schema migrations, rolling restarts, and TLS certificate rotations across production availability zones.

### Appendix Note 2
Operational Telemetry & Governance Context: All Borealis clusters emit structured OpenTelemetry spans every 15 seconds to the regional collector tier. Capacity planners review weekly p99 tail-latency histograms, compaction queue depths, WAL fsync durations, and cross-AZ egress budgets during Tuesday reliability reviews. Standard runbooks require dual-operator sign-off for schema migrations, rolling restarts, and TLS certificate rotations across production availability zones.

### Appendix Note 3
Operational Telemetry & Governance Context: All Borealis clusters emit structured OpenTelemetry spans every 15 seconds to the regional collector tier. Capacity planners review weekly p99 tail-latency histograms, compaction queue depths, WAL fsync durations, and cross-AZ egress budgets during Tuesday reliability reviews. Standard runbooks require dual-operator sign-off for schema migrations, rolling restarts, and TLS certificate rotations across production availability zones.

### Appendix Note 4
Operational Telemetry & Governance Context: All Borealis clusters emit structured OpenTelemetry spans every 15 seconds to the regional collector tier. Capacity planners review weekly p99 tail-latency histograms, compaction queue depths, WAL fsync durations, and cross-AZ egress budgets during Tuesday reliability reviews. Standard runbooks require dual-operator sign-off for schema migrations, rolling restarts, and TLS certificate rotations across production availability zones.

### Appendix Note 5
Operational Telemetry & Governance Context: All Borealis clusters emit structured OpenTelemetry spans every 15 seconds to the regional collector tier. Capacity planners review weekly p99 tail-latency histograms, compaction queue depths, WAL fsync durations, and cross-AZ egress budgets during Tuesday reliability reviews. Standard runbooks require dual-operator sign-off for schema migrations, rolling restarts, and TLS certificate rotations across production availability zones.

### Appendix Note 6
Operational Telemetry & Governance Context: All Borealis clusters emit structured OpenTelemetry spans every 15 seconds to the regional collector tier. Capacity planners review weekly p99 tail-latency histograms, compaction queue depths, WAL fsync durations, and cross-AZ egress budgets during Tuesday reliability reviews. Standard runbooks require dual-operator sign-off for schema migrations, rolling restarts, and TLS certificate rotations across production availability zones.

### Appendix Note 7
Operational Telemetry & Governance Context: All Borealis clusters emit structured OpenTelemetry spans every 15 seconds to the regional collector tier. Capacity planners review weekly p99 tail-latency histograms, compaction queue depths, WAL fsync durations, and cross-AZ egress budgets during Tuesday reliability reviews. Standard runbooks require dual-operator sign-off for schema migrations, rolling restarts, and TLS certificate rotations across production availability zones.

### Appendix Note 8
Operational Telemetry & Governance Context: All Borealis clusters emit structured OpenTelemetry spans every 15 seconds to the regional collector tier. Capacity planners review weekly p99 tail-latency histograms, compaction queue depths, WAL fsync durations, and cross-AZ egress budgets during Tuesday reliability reviews. Standard runbooks require dual-operator sign-off for schema migrations, rolling restarts, and TLS certificate rotations across production availability zones.

