# Postmortem: Incident #412 — Checkout Latency Spike

## Incident Summary
- **Date**: 2026-03-14 (Duration: 42 minutes, 14:12–14:54 UTC)
- **Severity**: SEV-1
- **Impact**: Checkout API `p99` latency jumped from `180 ms` to `4,800 ms`, causing 11.4% of payment confirmations to time out.

## Root Cause Analysis
Two compounding configuration errors triggered **PostgreSQL connection pool exhaustion**:

1. **PgBouncer Pool Mode Drift**: During an infrastructure Terraform refactor three days earlier, the checkout database pooler reverted from `transaction` pooling back to `session` pooling. Idle keep-alive connections from the Node.js checkout workers held server connections open indefinitely.
2. **Unbounded Retry Storm**: When a brief 400 ms storage blip occurred at 14:12 UTC, the upstream order-orchestrator retried failed checkout calls immediately without exponential backoff or jitter. Concurrent requests tripled within 90 seconds, saturating all 250 `max_connections` on the primary PostgreSQL instance.

## Timeline & Mitigation
- `14:12 UTC`: Storage IOPS spike triggers initial slow queries; orchestrator begins aggressive retries.
- `14:17 UTC`: On-call paged by multi-window availability burn-rate alert.
- `14:26 UTC`: Circuit breaker manually enabled on order-orchestrator to shed 30% non-critical status polling.
- `14:38 UTC`: Reverted PgBouncer `pool_mode = transaction` and bounced pooler pods; active DB connections dropped from 250 to 48.
- `14:54 UTC`: Checkout error rate and p99 latency returned to baseline.

## Action Items
- Add CI policy check (OPA/Conftest) blocking Terraform PRs that alter `pool_mode` away from `transaction` on OLTP clusters.
- Enforce capped exponential backoff with full jitter (`max_retries = 2`) in the shared gRPC client library.
- Configure PostgreSQL `idle_in_transaction_session_timeout = 15s` across all production RDS clusters.
