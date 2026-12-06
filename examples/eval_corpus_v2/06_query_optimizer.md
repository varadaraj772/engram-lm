# Cost-Based Query Optimizer
The Borealis cost-based optimizer (CBO) uses HyperLogLog cardinality sketches refreshed every 6 hours.
Hash joins spill to NVMe scratch space when memory per query exceeds the 512 MB work_mem_limit.
Vectorized execution is enabled by default for analytical scans exceeding 10,000 rows.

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

