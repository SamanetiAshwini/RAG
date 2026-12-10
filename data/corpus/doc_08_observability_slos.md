# Service Observability, Distributed Tracing & SLOs

## Service Level Objectives (SLOs)
Tier-1 customer-facing services operate under two primary SLOs measured over a rolling **28-day window**:

- **Availability SLO (`99.95%`)**: Allows an error budget of roughly **21.6 minutes** of full downtime per 28 days. Health-check probes and client-caused `4xx` responses (excluding `429` from internal capacity limits) are excluded from the bad-request numerator.
- **Latency SLO (`p99 <= 250 ms`)**: Computed from edge gateway histograms (`http_server_request_duration_seconds_bucket`).

## Multi-Window Error Budget Burn-Rate Alerts
Static threshold paging (such as "alert if 5xx > 1% for 1 minute") causes severe alert fatigue during brief traffic blips. All Tier-1 teams must use **multi-window burn-rate alerts**:

- **Page (SEV-1/SEV-2)**: 2% of the 28-day error budget consumed in **1 hour** (burn rate `14.4x`) AND confirmed over a **5-minute** short window.
- **Ticket (Low-urgency)**: 5% of the 28-day error budget consumed in **6 hours** (burn rate `6x`) AND confirmed over a **30-minute** short window.

## OpenTelemetry Distributed Tracing & Tail Sampling
Services propagate W3C `traceparent` headers and inject a canonical `correlation_id` into all structured JSON logs. Because recording 100% of spans at peak QPS is cost-prohibitive, OpenTelemetry Collectors apply **tail-based sampling**:

1. **100% retention** for traces containing any `ERROR` span or total duration `> 500 ms`.
2. **5% head/probabilistic retention** for healthy, fast baseline traces to preserve latency distribution visibility.
3. Spans are held in collector memory for a `decision_wait = 10s` window before sampling decisions finalize.
