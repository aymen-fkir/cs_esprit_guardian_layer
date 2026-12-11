# Runbooks

## When something goes wrong

| Symptom | Likely cause | Fix |
|---|---|---|
| No readings in `telemetry-validated` | Validation job failed or signature verify could not reach Twin MCP | Check `docker compose logs jobmanager`; verify `KEY_SOURCE`, `MCP_URL` and device keys; Flink should restart from checkpoint |
| Many `telemetry-dlq` messages | Bad payloads, JWE keys out of sync, or a sink failure | Inspect `error_code`: `E1xx` parse/JWE, `E2xx` signature, `E3xx` schema, `E4xx` validation, `E500/E502/E504` Triton, `E503` Supabase sink |
| `E151_JWE_DECRYPT_FAILED` after rotation | Old key outside grace window or Vault template not re-rendered | Check `/vault/secrets` and `private.prev.json`, the 3600 s overlap and Vault Agent logs |
| `E200_BAD_SIGNATURE` | Device key rotated or Twin key provider misconfigured | Verify `KEY_SOURCE` and `get_device_key()`; retry logic already handles two refreshes |
| Brain never acts | Verdict missing or signature invalid | Check `telemetry-confirmation` and the Brain's `WAITING_FOR_GUARDIAN_TRUST` buffer; fail-closed is expected |
| Action Taker does nothing | `ACTION_TAKER_DRY_RUN=true`, or MCP unreachable | Check the dry-run flag and mTLS certs; offsets rewind after MCP failure |
| Triton inference timeouts | Triton down or overloaded | `E504`; validate with `triton-validate`, check `TRITON_GRPC_URL`, chunking and async capacity |
| Postgres sink errors | Pooler connections exhausted or RLS denial | Check `E503`, the `transform_writer` / `inference_writer` roles and Supabase pooler limits |
| Grafana has no logs | Fluent Bit not shipping or wrong index | Check `logs-*` in OpenSearch, `enrich.lua` routing and prod vs dev config |
| Deploy failed | Any deploy step failed | `deploy_model` restores the previous volume, Triton state and aliases, and emails reviewers; see [Triton deploy](../triton-deploy.md) |
| Multiple Triton versions READY | Reconcile failure | Hourly `reconcile_triton` emails reviewers; roll back to the single version matching the MLflow `production` alias |

## Safe restart order

1. `docker compose -f docker-compose.dev.yml ps` to see which services are unhealthy.
2. Inspect `docker compose logs <service>` before restarting; Flink jobs recover from checkpoints.
3. Restart the JobManager/TaskManagers first, then submitters. Kafka and the DB can stay up.
4. After recovery, confirm topics with `docker compose logs kafka-init` and check the DLQ count
   returns to zero.

## Secret rotation checklist

1. Run `infra/vault/scripts/rotate_keys.py` or the systemd timer.
2. Confirm new **and** previous versions appear in `/vault/secrets` within 30 s.
3. Watch for a rotation webhook (`GUARDIAN_ROTATION_URL`).
4. Check that no `E151` / `E200` errors spike during the 3600 s overlap.

See [Vault](../deployment/vault.md).

## Never do these

- Do not commit `secrets/` or `vault/secrets/` contents.
- Do not change `secrets/postgres_password.txt` while a Postgres volume is live without altering
  the role or recreating the volume.
- Do not run `terraform destroy` against the production broker environment without a change
  window (see the warning in [`../RUN_DEPLOYMENT.md`](../RUN_DEPLOYMENT.md)).
- Do not approve a model outside the [comparison gate](../mlops/comparison-gate.md).

## Related

[OpenSearch logging](../devops/opensearch-logging-quickref.md) · [Compose topology](../deployment/compose-topology.md) ·
[Test suite](../testing/test-suite.md)
