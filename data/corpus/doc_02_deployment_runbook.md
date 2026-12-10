# Production Deployment & Canary Rollback Runbook

## Release Pipeline Stages
All production microservice deployments follow a four-stage progressive delivery pipeline managed by Argo Rollouts:

1. **Pre-flight checks**: Container image signature verification, database migration lock check, and synthetic smoke suite against staging.
2. **Canary 5%**: Route 5% of production traffic to the new ReplicaSet for **10 minutes** while evaluating automated analysis templates.
3. **Canary 25%**: Expand traffic weight to 25% for **15 minutes** if SLO error-budget burn remains below threshold.
4. **Full Promotion (100%)**: Shift remaining traffic and retain the previous ReplicaSet scaled down for 24 hours to support rapid manual revert.

## Automated Rollback Triggers
Argo Rollouts queries Prometheus every 60 seconds during a canary window. An **automatic abort and rollback** triggers immediately if any of the following conditions hold for two consecutive intervals:

- HTTP `5xx` error rate exceeds **1.0%** (or exceeds baseline by more than `0.5%`).
- `p99` request latency increases by more than **35%** above the 1-hour trailing baseline.
- Pod crash-loop restarts (`kube_pod_container_status_restarts_total`) exceed `2` within 5 minutes.

## Database Schema Migrations
Schema changes must remain **backward-compatible (expand-and-contract)** across N and N-1 application versions so rollbacks never fail on missing columns.

- Never run `ALTER TABLE ... ADD COLUMN ... DEFAULT` with a non-null volatile expression on tables larger than 10 million rows without `lock_timeout = '2s'`.
- Destructive column drops are deferred to a separate cleanup PR at least 48 hours after 100% rollout stabilization.

## Manual Emergency Rollback Procedure
If an issue slips past automated canary analysis (such as slow memory leaks or downstream saturation):

```bash
kubectl argo rollouts abort <service-name> -n prod
kubectl argo rollouts undo <service-name> -n prod
```

After aborting, post an update in `#inc-deployments` with the offending commit SHA, affected canary percentage, and Grafana dashboard snapshot. Do **not** merge hotfixes directly onto `main` during an active rollback without clearing the incident commander.
