# Guardian Kafka Cluster on OpenStack (Terraform + Ansible + Podman)

## Architecture

- **Brokers (`kafka-1`, `kafka-2`, `kafka-3`, ...):** Separate OpenStack VMs (`Ubuntu 24.04 LTS`, `G0.basic.2c4g`) with persistent NVMe Cinder volumes mounted at `/var/lib/kafka` (Kafka logs in `/var/lib/kafka/data`), running `docker.io/apache/kafka:4.3.1` under **Podman** managed by `systemd` (`kafka-broker.service`).
- **L4 TLS Gateway & SSH Bastion (`kafka-gw`):** Holds external Floating IP `197.5.133.180` and runs HAProxy in TCP passthrough mode (`29094 -> 10.42.0.11:9094`, `29095 -> 10.42.0.12:9094`, `29096 -> 10.42.0.13:9094`, etc.). TLS (`SASL_SSL`) is terminated end-to-end by each Kafka broker.
- **Dedicated Forward Proxy (`kafka-proxy`):** Holds external Floating IP `197.5.133.134` and runs Tinyproxy (`10.42.0.9:3128`) for broker egress (`apt` and `podman pull`).
- **Local Kafka UI:** Defined as service `kafka-ui` in `../../docker-compose.deployment.yaml` and available at `http://127.0.0.1:8080`.

## Common Operations

### Turn All Brokers On / Off Quickly
```bash
# Container-level stop/start (~2–3 seconds, preserves VMs)
bash infra/openstack/scripts/brokers-ctl.sh stop
bash infra/openstack/scripts/brokers-ctl.sh start
bash infra/openstack/scripts/brokers-ctl.sh status

# Optional: VM-level stop/start via OpenStack Nova
bash infra/openstack/scripts/brokers-ctl.sh stop --vms
bash infra/openstack/scripts/brokers-ctl.sh start --vms
```

### Rolling Zero-Downtime Broker Update
```bash
ANSIBLE_CONFIG=infra/openstack/ansible/ansible.cfg \
  ansible-playbook infra/openstack/ansible/playbooks/update_brokers.yml
```
Pass `-e kafka_image=docker.io/apache/kafka:<new_tag>` to upgrade the container image one broker at a time while checking `UnderReplicatedPartitions == 0` between nodes.

### Create & Deploy a New Broker on the Fly
```bash
bash infra/openstack/scripts/add-broker.sh 4
```
This appends broker `4` (`role = "broker"`) to `terraform.tfvars`, provisions its VM and NVMe volume with Terraform, issues a CA-signed SAN TLS keystore via `manage-certs.sh`, configures HAProxy + Podman via Ansible, and updates local `kafka-ui`.

### Start / Refresh Local Kafka UI
```bash
bash infra/openstack/scripts/render-kafka-ui.sh
```
Or directly via Docker Compose:
```bash
docker compose -f docker-compose.deployment.yaml up -d kafka-ui
```
