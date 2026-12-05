locals {
  gateway_floating_ip = var.existing_floating_ip
  gateway_private_ip  = openstack_networking_port_v2.gateway.all_fixed_ips[0]
  proxy_floating_ip   = var.proxy_floating_ip
  proxy_private_ip    = openstack_networking_port_v2.proxy.all_fixed_ips[0]

  broker_details = {
    for id in local.sorted_broker_ids : "kafka-${id}" => {
      node_id        = tonumber(id)
      hostname       = "kafka-${id}"
      instance_id    = openstack_compute_instance_v2.broker[id].id
      instance_name  = openstack_compute_instance_v2.broker[id].name
      kafka_roles    = var.brokers[id].role
      private_ip     = openstack_networking_port_v2.broker[id].all_fixed_ips[0]
      external_host  = local.gateway_floating_ip
      external_port  = var.kafka_external_base_port + tonumber(id)
      data_volume_id = openstack_blockstorage_volume_v3.kafka_data[id].id
    }
  }

  proxy_command = "ssh -i ${local.ssh_priv_key_path} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -W %h:%p ${var.ssh_user}@${local.gateway_floating_ip}"

  ansible_inventory = {
    all = {
      vars = {
        ansible_user                 = var.ssh_user
        ansible_ssh_private_key_file = local.ssh_priv_key_path
        ansible_python_interpreter   = "/usr/bin/python3"
        kafka_cluster_id             = var.kafka_cluster_id
        kafka_controller_quorum      = local.quorum_voters
        kafka_gateway_floating_ip    = local.gateway_floating_ip
        kafka_gateway_private_ip     = local.gateway_private_ip
        kafka_proxy_floating_ip      = local.proxy_floating_ip
        kafka_proxy_private_ip       = local.proxy_private_ip
        kafka_forward_proxy_url      = "http://${local.proxy_private_ip}:3128"
        kafka_bootstrap_internal     = join(",", [for id in local.sorted_broker_ids : "${openstack_networking_port_v2.broker[id].all_fixed_ips[0]}:19094"])
        kafka_bootstrap_external     = join(",", [for id in local.sorted_broker_ids : "${local.gateway_floating_ip}:${var.kafka_external_base_port + tonumber(id)}"])
        kafka_check_brokers_internal = join(" ", [for id in local.sorted_broker_ids : "${openstack_networking_port_v2.broker[id].all_fixed_ips[0]}:19094"])
      }
      children = {
        kafka_proxy = {
          hosts = {
            kafka-proxy = {
              ansible_host            = local.proxy_floating_ip
              ansible_ssh_common_args = "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null"
              proxy_private_ip        = local.proxy_private_ip
              openstack_server_id     = openstack_compute_instance_v2.proxy.id
            }
          }
        }
        kafka_gateway = {
          hosts = {
            kafka-gw = {
              ansible_host            = local.gateway_floating_ip
              ansible_ssh_common_args = "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null"
              gateway_private_ip      = local.gateway_private_ip
              openstack_server_id     = openstack_compute_instance_v2.gateway.id
            }
          }
        }
        kafka_brokers = {
          hosts = {
            for host, b in local.broker_details : host => {
              ansible_host            = b.private_ip
              ansible_ssh_common_args = "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ProxyCommand=\"${local.proxy_command}\""
              kafka_node_id           = b.node_id
              kafka_roles             = b.kafka_roles
              kafka_private_ip        = b.private_ip
              kafka_external_host     = b.external_host
              kafka_external_port     = b.external_port
              kafka_data_volume_id    = b.data_volume_id
              openstack_server_id     = b.instance_id
            }
          }
        }
      }
    }
  }
}

resource "local_file" "ansible_inventory" {
  content         = yamlencode(local.ansible_inventory)
  filename        = abspath("${path.module}/../ansible/inventory/hosts.yml")
  file_permission = "0644"
}

resource "local_file" "cluster_inventory_json" {
  content = jsonencode({
    cluster_name        = var.cluster_name
    kafka_cluster_id    = var.kafka_cluster_id
    gateway_floating_ip = local.gateway_floating_ip
    gateway_private_ip  = local.gateway_private_ip
    quorum_voters       = local.quorum_voters
    bootstrap_external  = join(",", [for id in local.sorted_broker_ids : "${local.gateway_floating_ip}:${var.kafka_external_base_port + tonumber(id)}"])
    bootstrap_internal  = join(",", [for id in local.sorted_broker_ids : "${openstack_networking_port_v2.broker[id].all_fixed_ips[0]}:19094"])
    brokers             = local.broker_details
  })
  filename        = "${local.repo_root}/secrets/openstack_provider/cluster_inventory.json"
  file_permission = "0600"
}

output "gateway_floating_ip" {
  description = "External Floating IP of the L4 TCP passthrough & SSH bastion gateway."
  value       = local.gateway_floating_ip
}

output "brokers" {
  description = "Provisioned Kafka broker metadata keyed by kafka-<id>."
  value       = local.broker_details
}

output "quorum_voters" {
  description = "KRaft controller quorum voters string."
  value       = local.quorum_voters
}

output "bootstrap_external" {
  description = "External SASL_SSL bootstrap servers."
  value       = join(",", [for id in local.sorted_broker_ids : "${local.gateway_floating_ip}:${var.kafka_external_base_port + tonumber(id)}"])
}

output "bootstrap_internal" {
  description = "Internal SASL_SSL bootstrap servers (Private IPs on port 19094)."
  value       = join(",", [for id in local.sorted_broker_ids : "${openstack_networking_port_v2.broker[id].all_fixed_ips[0]}:19094"])
}
