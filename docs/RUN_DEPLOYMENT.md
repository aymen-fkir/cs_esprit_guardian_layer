# Guardian Kafka Cluster on OpenStack (Terraform + Ansible + Podman)

## Architecture

- **Kafka Brokers (`kafka-1`, `kafka-2`, `kafka-3`, ...):** Separate OpenStack VMs (`Ubuntu 24.04 LTS`, default `G0.basic.2c4g`) with persistent NVMe Cinder volumes mounted at `/var/lib/kafka` (Kafka logs in `/var/lib/kafka/data`), running `docker.io/apache/kafka:4.3.1` under **Podman** managed by `systemd` (`kafka-broker.service`).
- **L4 TLS Gateway & SSH Bastion (`kafka-gw`):** Holds `<GATEWAY_FLOATING_IP>` and runs HAProxy in TCP passthrough mode (`29093 + <node_id>` → broker private IP `:9094`). TLS (`SASL_SSL`) is terminated end-to-end by each Kafka broker.
- **Dedicated Egress Forward Proxy (`kafka-proxy`):** Holds `<PROXY_FLOATING_IP>` and runs Tinyproxy (`:3128`) on the private subnet for broker `apt` and `podman pull` egress traffic.
- **Local Kafka UI:** Defined as service `kafka-ui` in [`docker-compose.deployment.yaml`](../compose/services/compose.kafka-ui-openstack.yml) and served at `http://127.0.0.1:8080`.

---

## Prerequisites

1. **Tools installed locally:** `terraform`, `ansible-playbook`, `openstack`, `docker` (with Compose), `openssl`, and `jq`.
2. **OpenStack credentials:** `secrets/openstack_provider/cloud.yaml` configured for cloud `felcloud`.
3. **Kafka SASL secrets:** `secrets/kafka_{broker,admin,client,twin,brain,broadcast,action_taker}_password.txt` (hexadecimal passwords; never commit `secrets/`).

---

## 1. Start / Provision a Full Deployment

```bash
# 1. Configure Terraform variables (set existing_floating_ip and proxy_floating_ip)
cp infra/openstack/terraform/terraform.tfvars.example infra/openstack/terraform/terraform.tfvars

# 2. Initialize providers and provision OpenStack VMs, network, security group, and volumes
OS_CLIENT_CONFIG_FILE="$(pwd)/secrets/openstack_provider/cloud.yaml" OS_CLOUD=felcloud \
  terraform -chdir=infra/openstack/terraform init

OS_CLIENT_CONFIG_FILE="$(pwd)/secrets/openstack_provider/cloud.yaml" OS_CLOUD=felcloud \
  terraform -chdir=infra/openstack/terraform apply

# 3. Generate persistent CA and per-broker SAN TLS keystores
bash infra/openstack/scripts/manage-certs.sh

# 4. Wait for SSH on all VMs, then deploy proxy, gateway, Podman brokers, topics, and ACLs
ANSIBLE_CONFIG=infra/openstack/ansible/ansible.cfg \
  ansible all -m wait_for_connection -a "timeout=180"

ANSIBLE_CONFIG=infra/openstack/ansible/ansible.cfg \
  ansible-playbook infra/openstack/ansible/playbooks/site.yml

# 5. Generate Kafka UI config and start the local Docker kafka-ui service
bash infra/openstack/scripts/render-kafka-ui.sh
```

*(Tip: Prefix `ansible` / `ansible-playbook` commands with `PYTHONWARNINGS="ignore:DSA is deprecated"` if you want to silence the upstream `ansible-core` startup import warning.)*

---

## 2. Verify Deployment Health

```bash
# Check container service status on all brokers
bash infra/openstack/scripts/brokers-ctl.sh status

# Verify TLS handshake against external ports (29094, 29095, 29096, ...)
GW_IP="$(jq -r '.gateway_floating_ip' secrets/openstack_provider/cluster_inventory.json)"
openssl s_client -connect "${GW_IP}:29094" \
  -CAfile secrets/kafka/openstack/ca.crt \
  -verify_ip "${GW_IP}" -verify_return_error </dev/null

# Verify local Kafka UI cluster status
curl -fsS http://127.0.0.1:8080/api/clusters | jq .
```

---

## 3. Quick Start / Stop / Restart (Without Destroying)

### Broker Containers Only (~2–3 seconds; keeps VMs & IPs running)
```bash
bash infra/openstack/scripts/brokers-ctl.sh stop
bash infra/openstack/scripts/brokers-ctl.sh start
bash infra/openstack/scripts/brokers-ctl.sh restart
bash infra/openstack/scripts/brokers-ctl.sh status
```

### Broker OpenStack VMs (Frees compute; preserves data volumes & IPs)
```bash
bash infra/openstack/scripts/brokers-ctl.sh stop --vms
bash infra/openstack/scripts/brokers-ctl.sh start --vms
bash infra/openstack/scripts/brokers-ctl.sh status --vms
```

### Local Docker Kafka UI
```bash
docker compose -f docker-compose.deployment.yaml down
docker compose -f docker-compose.deployment.yaml up -d kafka-ui
```

---

## 4. Rolling Zero-Downtime Broker Updates

Updates one broker at a time (`serial: 1`) and verifies `UnderReplicatedPartitions == 0` before advancing:

```bash
# Re-apply config, certs, or entrypoint changes with zero downtime
ANSIBLE_CONFIG=infra/openstack/ansible/ansible.cfg \
  ansible-playbook infra/openstack/ansible/playbooks/update_brokers.yml

# Upgrade Kafka container image across the cluster
ANSIBLE_CONFIG=infra/openstack/ansible/ansible.cfg \
  ansible-playbook infra/openstack/ansible/playbooks/update_brokers.yml \
  -e kafka_image=docker.io/apache/kafka:4.3.1

# Re-apply topics and ACLs idempotently
ANSIBLE_CONFIG=infra/openstack/ansible/ansible.cfg \
  ansible-playbook infra/openstack/ansible/playbooks/init_topics.yml
```

---

## 5. Add a New Broker on the Fly & Rebalance Partitions

Provision a new broker (`4`–`16`), issue its CA-signed TLS keystore, register it on `kafka-gw`, join the KRaft cluster, and refresh local `kafka-ui`:

```bash
# Add Broker 4 with default flavor
bash infra/openstack/scripts/add-broker.sh 4

# Or specify a custom flavor and immediately rebalance existing topic partitions
bash infra/openstack/scripts/add-broker.sh 4 G0.basic.4c8g --rebalance
```

To rebalance existing topic partitions across all active brokers separately:

```bash
# Preview reassignment plan without moving data
bash infra/openstack/scripts/rebalance-brokers.sh --dry-run

# Execute reassignment and wait for verification
bash infra/openstack/scripts/rebalance-brokers.sh
```

---

## 6. Destroy / Tear Down Deployment

> [!WARNING]
> `terraform destroy` deletes all broker VMs, gateway/proxy VMs, private networking, and **persistent NVMe data volumes**. Pre-allocated Floating IPs are disassociated, not deleted.

```bash
# 1. Stop local Docker Kafka UI (and any local mock-twin containers)
docker compose -f docker-compose.deployment.yaml down
docker compose -f docker-compose.mock.yml down --remove-orphans

# 2. Destroy all Terraform-managed OpenStack resources
OS_CLIENT_CONFIG_FILE="$(pwd)/secrets/openstack_provider/cloud.yaml" OS_CLOUD=felcloud \
  terraform -chdir=infra/openstack/terraform destroy
```

---

## 7. Client Connections, Mock Producer & ACLs

- **Client code examples & ACL matrix:** See [`docs/kafka-client-guide.md`](kafka-client-guide.md).
- **Bulk load / mock twin container:** See [`docker-compose.mock.yml`](../compose/services/compose.mock-twin.yml).
