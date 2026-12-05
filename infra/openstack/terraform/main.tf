locals {
  repo_root         = abspath("${path.module}/../../..")
  ssh_priv_key_path = "${local.repo_root}/secrets/openstack_provider/kafka_ssh_key"
  ssh_pub_key_path  = "${local.repo_root}/secrets/openstack_provider/kafka_ssh_key.pub"
  sorted_broker_ids = sort([for id in keys(var.brokers) : id])
  controller_ids    = [for id in local.sorted_broker_ids : id if length(regexall("controller", var.brokers[id].role)) > 0]
  quorum_voters = join(",", [
    for id in local.controller_ids :
    "${id}@${openstack_networking_port_v2.broker[id].all_fixed_ips[0]}:9093"
  ])
}

data "openstack_networking_network_v2" "external" {
  name = var.external_network_name
}

data "openstack_images_image_v2" "broker_os" {
  name        = var.image_name
  most_recent = true
}

resource "tls_private_key" "ssh" {
  algorithm = "RSA"
  rsa_bits  = 4096
}

resource "local_sensitive_file" "ssh_private_key" {
  content         = tls_private_key.ssh.private_key_openssh
  filename        = local.ssh_priv_key_path
  file_permission = "0600"
}

resource "local_file" "ssh_public_key" {
  content         = tls_private_key.ssh.public_key_openssh
  filename        = local.ssh_pub_key_path
  file_permission = "0644"
}

resource "openstack_compute_keypair_v2" "kafka" {
  name       = "${var.cluster_name}-keypair"
  public_key = tls_private_key.ssh.public_key_openssh
}

resource "openstack_networking_network_v2" "kafka_net" {
  name           = "${var.cluster_name}-net"
  admin_state_up = true
}

resource "openstack_networking_subnet_v2" "kafka_subnet" {
  name            = "${var.cluster_name}-subnet"
  network_id      = openstack_networking_network_v2.kafka_net.id
  cidr            = var.subnet_cidr
  ip_version      = 4
  dns_nameservers = var.dns_nameservers
}

resource "openstack_networking_router_v2" "kafka_router" {
  name                = "${var.cluster_name}-router"
  admin_state_up      = true
  external_network_id = data.openstack_networking_network_v2.external.id
}

resource "openstack_networking_router_interface_v2" "kafka_router_if" {
  router_id = openstack_networking_router_v2.kafka_router.id
  subnet_id = openstack_networking_subnet_v2.kafka_subnet.id
}

# Security group for internal Kafka brokers (private network only; external traffic enters via gateway).
resource "openstack_networking_secgroup_v2" "kafka_sg" {
  name        = "${var.cluster_name}-sg"
  description = "Guardian Kafka cluster: intra-cluster SASL_SSL/KRaft and gateway L4 forwarding"
}

resource "openstack_networking_secgroup_rule_v2" "ssh" {
  for_each          = toset(var.allowed_ssh_cidrs)
  direction         = "ingress"
  ethertype         = "IPv4"
  protocol          = "tcp"
  port_range_min    = 22
  port_range_max    = 22
  remote_ip_prefix  = each.value
  security_group_id = openstack_networking_secgroup_v2.kafka_sg.id
}

resource "openstack_networking_secgroup_rule_v2" "kafka_external_tls" {
  for_each          = toset(var.allowed_kafka_cidrs)
  direction         = "ingress"
  ethertype         = "IPv4"
  protocol          = "tcp"
  port_range_min    = 9094
  port_range_max    = 9094
  remote_ip_prefix  = each.value
  security_group_id = openstack_networking_secgroup_v2.kafka_sg.id
}

resource "openstack_networking_secgroup_rule_v2" "kafka_gateway_ports" {
  for_each          = toset(var.allowed_kafka_cidrs)
  direction         = "ingress"
  ethertype         = "IPv4"
  protocol          = "tcp"
  port_range_min    = var.kafka_external_base_port + 1
  port_range_max    = var.kafka_external_base_port + 16
  remote_ip_prefix  = each.value
  security_group_id = openstack_networking_secgroup_v2.kafka_sg.id
}

resource "openstack_networking_secgroup_rule_v2" "kafka_inter_broker" {
  direction         = "ingress"
  ethertype         = "IPv4"
  protocol          = "tcp"
  port_range_min    = 19094
  port_range_max    = 19094
  remote_group_id   = openstack_networking_secgroup_v2.kafka_sg.id
  security_group_id = openstack_networking_secgroup_v2.kafka_sg.id
}

resource "openstack_networking_secgroup_rule_v2" "kafka_controller" {
  direction         = "ingress"
  ethertype         = "IPv4"
  protocol          = "tcp"
  port_range_min    = 9093
  port_range_max    = 9093
  remote_group_id   = openstack_networking_secgroup_v2.kafka_sg.id
  security_group_id = openstack_networking_secgroup_v2.kafka_sg.id
}

resource "openstack_networking_secgroup_rule_v2" "intra_icmp" {
  direction         = "ingress"
  ethertype         = "IPv4"
  protocol          = "icmp"
  remote_group_id   = openstack_networking_secgroup_v2.kafka_sg.id
  security_group_id = openstack_networking_secgroup_v2.kafka_sg.id
}

resource "openstack_networking_secgroup_rule_v2" "intra_proxy" {
  direction         = "ingress"
  ethertype         = "IPv4"
  protocol          = "tcp"
  port_range_min    = 3128
  port_range_max    = 3128
  remote_group_id   = openstack_networking_secgroup_v2.kafka_sg.id
  security_group_id = openstack_networking_secgroup_v2.kafka_sg.id
}

# Lightweight L4 TCP passthrough & SSH bastion gateway holding the pre-allocated Floating IP.
resource "openstack_networking_port_v2" "gateway" {
  name               = "${var.cluster_name}-port-gw"
  network_id         = openstack_networking_network_v2.kafka_net.id
  admin_state_up     = true
  security_group_ids = [openstack_networking_secgroup_v2.kafka_sg.id]

  fixed_ip {
    subnet_id  = openstack_networking_subnet_v2.kafka_subnet.id
    ip_address = cidrhost(var.subnet_cidr, 10)
  }
}

resource "openstack_compute_instance_v2" "gateway" {
  name        = "${var.cluster_name}-gw"
  image_id    = data.openstack_images_image_v2.broker_os.id
  flavor_name = var.gateway_flavor_name
  key_pair    = openstack_compute_keypair_v2.kafka.name

  network {
    port = openstack_networking_port_v2.gateway.id
  }

  user_data = <<-CLOUDINIT
    #cloud-config
    hostname: kafka-gw
    manage_etc_hosts: true
    package_update: false
  CLOUDINIT

  metadata = {
    role = "kafka-gateway"
  }

  depends_on = [openstack_networking_router_interface_v2.kafka_router_if]
}

resource "openstack_networking_floatingip_associate_v2" "gateway" {
  floating_ip = var.existing_floating_ip
  port_id     = openstack_networking_port_v2.gateway.id
  depends_on  = [openstack_compute_instance_v2.gateway]
}

# Dedicated egress forward proxy holding its own pre-allocated Floating IP.
resource "openstack_networking_port_v2" "proxy" {
  name               = "${var.cluster_name}-port-proxy"
  network_id         = openstack_networking_network_v2.kafka_net.id
  admin_state_up     = true
  security_group_ids = [openstack_networking_secgroup_v2.kafka_sg.id]

  fixed_ip {
    subnet_id  = openstack_networking_subnet_v2.kafka_subnet.id
    ip_address = cidrhost(var.subnet_cidr, 9)
  }
}

resource "openstack_compute_instance_v2" "proxy" {
  name        = "${var.cluster_name}-proxy"
  image_id    = data.openstack_images_image_v2.broker_os.id
  flavor_name = var.proxy_flavor_name
  key_pair    = openstack_compute_keypair_v2.kafka.name

  network {
    port = openstack_networking_port_v2.proxy.id
  }

  user_data = <<-CLOUDINIT
    #cloud-config
    hostname: kafka-proxy
    manage_etc_hosts: true
    package_update: false
  CLOUDINIT

  metadata = {
    role = "kafka-forward-proxy"
  }

  depends_on = [openstack_networking_router_interface_v2.kafka_router_if]
}

resource "openstack_networking_floatingip_associate_v2" "proxy" {
  floating_ip = var.proxy_floating_ip
  port_id     = openstack_networking_port_v2.proxy.id
  depends_on  = [openstack_compute_instance_v2.proxy]
}

resource "openstack_networking_port_v2" "broker" {
  for_each           = var.brokers
  name               = "${var.cluster_name}-port-${each.key}"
  network_id         = openstack_networking_network_v2.kafka_net.id
  admin_state_up     = true
  security_group_ids = [openstack_networking_secgroup_v2.kafka_sg.id]

  fixed_ip {
    subnet_id  = openstack_networking_subnet_v2.kafka_subnet.id
    ip_address = cidrhost(var.subnet_cidr, 10 + tonumber(each.key))
  }
}

resource "openstack_blockstorage_volume_v3" "kafka_data" {
  for_each    = var.brokers
  name        = "${var.cluster_name}-data-${each.key}"
  size        = var.data_volume_size_gb
  volume_type = var.data_volume_type
}

resource "openstack_compute_instance_v2" "broker" {
  for_each    = var.brokers
  name        = "${var.cluster_name}-${each.key}"
  image_id    = data.openstack_images_image_v2.broker_os.id
  flavor_name = coalesce(each.value.flavor_name, var.flavor_name)
  key_pair    = openstack_compute_keypair_v2.kafka.name

  network {
    port = openstack_networking_port_v2.broker[each.key].id
  }

  user_data = <<-CLOUDINIT
    #cloud-config
    hostname: kafka-${each.key}
    manage_etc_hosts: true
    package_update: false
  CLOUDINIT

  metadata = {
    role          = "kafka-broker"
    kafka_node_id = each.key
    kafka_roles   = each.value.role
  }

  depends_on = [openstack_networking_router_interface_v2.kafka_router_if]
}

resource "openstack_compute_volume_attach_v2" "kafka_data" {
  for_each    = var.brokers
  instance_id = openstack_compute_instance_v2.broker[each.key].id
  volume_id   = openstack_blockstorage_volume_v3.kafka_data[each.key].id
}
