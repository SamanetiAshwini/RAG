# Data Retention, PII Masking & Compliance Policy

## Retention Windows by Data Class
All persistent datastores enforce automated lifecycle expiration policies aligned with regulatory obligations:

| Data Category | Retention Period | Storage & Deletion Mechanism |
| --- | --- | --- |
| Ephemeral API request logs | `30 days` | S3 Lifecycle rule + OpenSearch ILM delete |
| Customer PII & account profiles | `Active + 90 days` post-closure | Hard delete across Postgres + Iceberg compaction |
| Financial & payment audit trails | `7 years` | Immutable WORM S3 Object Lock (cannot be purged early) |
| ML training snapshots | `18 months` | Tokenized entity IDs; raw PII stripped prior to ingestion |

## GDPR & CCPA Data Subject Requests (DSR)
Verified user deletion requests ("Right to Erasure") must complete within **30 calendar days** under our GDPR compliance SLA:

1. The DSR orchestrator marks the user `pending_erasure` in the Identity Service and revokes all active JWT refresh token families.
2. Downstream deletion workers purge user records from PostgreSQL, Redis online feature store, and Qdrant vector payloads within 24 hours.
3. Offline Apache Iceberg tables execute asynchronous `DELETE` + `rewrite_data_files` compaction jobs on Sunday maintenance windows to purge historical rows from Parquet files.
4. Financial ledger entries required by tax law are **pseudonymized** rather than deleted, replacing direct identifiers with a one-way cryptographic salt discarded from the key vault.

## PII Masking in Logs and LLM Prompts
Structured application logs pass through a Fluent Bit regex + NER scrubber before shipping to centralized storage, redacting credit card numbers, SSNs, bearer tokens, and email addresses. Unmasked PII must never be forwarded to third-party LLM providers.
