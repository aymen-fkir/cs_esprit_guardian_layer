variable "cloud_name" {
  description = "Cloud entry name in secrets/openstack_provider/cloud.yaml."
  type        = string
  default     = "felcloud"
}

variable "cluster_name" {
  description = "Prefix used for all OpenStack network, security, volume, and compute resources."
  type        = string
  default     = "guardian-kafka"
}

variable "kafka_cluster_id" {
  description = "KRaft cluster UUID shared across all Kafka brokers."
  type        = string
  default     = "4L6g3nShT-eMCtK--X86sw"
}

variable "external_network_name" {
  description = "OpenStack external network name for router gateway and floating IPs."
  type        = string
  default     = "INTERNET"
}

variable "existing_floating_ip" {
  description = "Pre-allocated OpenStack Floating IP address attached to the L4 TCP passthrough & SSH bastion gateway."
  type        = string
  default     = "197.5.133.180"
}

variable "proxy_floating_ip" {
  description = "Pre-allocated OpenStack Floating IP address attached to the dedicated egress forward proxy."
  type        = string
  default     = "197.5.133.134"
}

variable "gateway_flavor_name" {
  description = "OpenStack compute flavor for the lightweight gateway / SSH bastion node."
  type        = string
  default     = "G0.basic.1c1g"
}

variable "proxy_flavor_name" {
  description = "OpenStack compute flavor for the dedicated egress forward proxy node."
  type        = string
  default     = "G0.basic.1c1g"
}

variable "kafka_external_base_port" {
  description = "Base external TCP port on the gateway FIP; broker N is exposed on base_port + N (e.g. 29094, 29095, 29096)."
  type        = number
  default     = 29093
}

variable "subnet_cidr" {
  description = "Private tenant CIDR for inter-broker and KRaft controller traffic."
  type        = string
  default     = "10.42.0.0/24"
}

variable "dns_nameservers" {
  description = "DNS resolvers configured on the private subnet."
  type        = list(string)
  default     = ["1.1.1.1", "8.8.8.8"]
}

variable "image_name" {
  description = "OpenStack image name for broker and gateway nodes."
  type        = string
  default     = "Ubuntu 24.04 LTS - Noble Numbat"
}

variable "flavor_name" {
  description = "OpenStack compute flavor for broker nodes."
  type        = string
  default     = "G0.basic.2c4g"
}

variable "data_volume_size_gb" {
  description = "Size (GB) of the persistent Cinder volume attached to each broker for Kafka logs."
  type        = number
  default     = 20
}

variable "data_volume_type" {
  description = "Cinder volume type for persistent Kafka data volumes."
  type        = string
  default     = "NVMe"
}

variable "ssh_user" {
  description = "Default SSH login user for the chosen image."
  type        = string
  default     = "ubuntu"
}

variable "allowed_ssh_cidrs" {
  description = "CIDRs permitted to reach port 22 (SSH/Ansible) on the gateway."
  type        = list(string)
  default     = ["0.0.0.0/0"]
}

variable "allowed_kafka_cidrs" {
  description = "CIDRs permitted to reach external SASL_SSL Kafka ports (29094-29110) on the gateway."
  type        = list(string)
  default     = ["0.0.0.0/0"]
}

variable "brokers" {
  description = <<-EOT
    Map of Kafka broker node IDs to configuration.
    Use role = "broker,controller" for the initial 3 quorum nodes, and role = "broker"
    when adding new brokers on the fly so existing quorum voters remain unchanged.
  EOT
  type = map(object({
    role        = optional(string, "broker")
    flavor_name = optional(string, null)
  }))
  default = {
    "1" = { role = "broker,controller" }
    "2" = { role = "broker,controller" }
    "3" = { role = "broker,controller" }
  }
}
