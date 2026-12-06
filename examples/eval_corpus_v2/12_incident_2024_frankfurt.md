# Incident INC-2024-114 (Frankfurt)
On 2024-11-12, eu-central-1 experienced elevated Raft commit latency due to NVMe thermal throttling on rack B4.
Mitigation patched Borealis to v4.2.3 by capping background compaction concurrency to 4 threads per node.
No data loss occurred; p99 write latency returned below 12 ms within 22 minutes.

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

