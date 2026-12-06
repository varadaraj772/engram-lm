# Internal TPC-C Benchmark Notes
On 48-node c6i.8xlarge clusters, Borealis v4.2 sustained 140,000 tpmC at 98.4% efficiency.
Hotspot mitigation enabled follower reads (`AS OF SYSTEM TIME -5s`) for read-heavy reporting.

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

