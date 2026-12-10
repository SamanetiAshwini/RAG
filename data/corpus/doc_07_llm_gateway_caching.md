# LLM Gateway Routing, Semantic Caching & Fallbacks

## Request Routing & Model Tiers
The internal LLM Gateway abstracts model providers behind an OpenAI-compatible REST interface and selects models based on latency, cost, and task complexity budgets:

- **`fast` tier**: Used for classification, entity extraction, and query rewriting (`< 400 ms` p95 target, max 2,000 output tokens).
- **`reasoning` tier**: Used for code review, multi-step synthesis, and RAG grounded answer generation (`< 3.5 s` p95 target).

## Two-Layer Response Caching
To reduce inference spend and tail latency on repetitive queries, the gateway implements a two-layer cache backed by Redis Vector Search:

1. **Exact-match cache**: Normalized prompt + system instruction + model ID SHA-256 hash (`TTL = 24 hours`). Zero false-positive risk.
2. **Semantic cache**: Embeds the user query and checks for cosine similarity `>= 0.94` within the same `tenant_id` and `prompt_template_version` namespace (`TTL = 6 hours`). High-stakes domains (medical, legal, billing mutations) disable semantic caching (`bypass_semantic_cache = true`) to prevent subtle parameter mismatches from returning stale answers.

## Provider Fallback & Circuit Breaking
If the primary LLM provider returns HTTP `429` or `5xx` for more than **5% of requests over a 60-second rolling window**, the gateway trips its circuit breaker and routes traffic to the secondary region or fallback model family.

- Streaming requests that fail *before* the first token is flushed are transparently retried once on the fallback provider.
- Requests that fail *mid-stream* emit a structured `stream_interrupted` SSE event rather than splicing outputs from two different models.

## Prompt Injection Guardrails
Incoming user inputs are scanned by a lightweight classifier (`latency < 12 ms`) before prompt assembly. Requests flagged for instruction override or secret-exfiltration patterns are blocked with HTTP `400` and logged with a redacted snippet.
