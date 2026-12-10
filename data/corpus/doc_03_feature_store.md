# Real-Time Feature Store Architecture

## Dual-Store Design
The ML Platform Feature Store provides consistent feature definitions across offline model training and low-latency online inference using a dual-storage architecture:

- **Offline Store (Apache Iceberg on S3)**: Stores historical feature snapshots partitioned by `event_date` and `entity_id`. Used for batch training dataset generation, backfills, and drift baselines.
- **Online Store (Redis Cluster)**: Stores only the latest materialized feature vector per entity key with a configurable TTL (default 72 hours) to serve real-time inference at `< 8 ms` p99 read latency.

## Preventing Data Leakage via Point-in-Time Joins
Training datasets must reflect only feature values that were actually known **at or before** each labeled observation timestamp (`label_ts`). Standard SQL equality joins risk future data leakage when features are updated asynchronously.

The Feature Store compiler enforces **point-in-time (ASOF) joins**:
- For every `(entity_id, label_ts)` row, the engine selects the latest feature record satisfying `feature_ts <= label_ts` within a bounded `ttl_lookback` window (typically 7 days).
- Records with `feature_ts > label_ts` are strictly excluded, preventing temporal leakage during model evaluation.

## Feature Freshness SLAs
Streaming features computed in Flink are categorized into three freshness tiers:

| Tier | Max Materialization Lag | Fallback Behavior on Miss |
| --- | --- | --- |
| `Tier-0 (Fraud/Risk)` | `<= 2 seconds` | Return safe default + emit `feature_stale_fallback` metric |
| `Tier-1 (Ranking)` | `<= 60 seconds` | Serve last cached value up to 6 hours |
| `Tier-2 (Batch Daily)` | `<= 24 hours` | Impute with global training median |

## Training-Serving Skew Detection
Every night, a validation job samples 1% of live online inference feature payloads logged to Kafka and compares their distributions against the offline feature table computed from raw event logs over the same time window. If the **Population Stability Index (PSI)** exceeds `0.20` or null rates diverge by more than `3%`, PagerDuty alerts the feature owner.
