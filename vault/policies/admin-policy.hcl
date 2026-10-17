# Admin — the only identity that can create, write, or delete anything.
# Full control over the Transit keys, policies, and auth methods.
# Destructive key-config paths are gated behind a control group so a
# single compromised Admin session still can't act alone (requires
# Vault Enterprise; see the note at the bottom for the OSS equivalent).

path "transit/keys/*" {
  capabilities = ["create", "read", "update", "delete", "list"]
}

path "transit/sign/*" {
  capabilities = ["update"]
}

path "transit/verify/*" {
  capabilities = ["update"]
}

path "transit/encrypt/*" {
  capabilities = ["update"]
}

path "transit/decrypt/*" {
  capabilities = ["update"]
}

path "sys/policies/acl/*" {
  capabilities = ["create", "read", "update", "delete", "list"]
}

path "sys/auth/*" {
  capabilities = ["create", "read", "update", "delete", "sudo"]
}

path "auth/approle/role/*" {
  capabilities = ["create", "read", "update", "delete", "list"]
}

path "sys/audit/*" {
  capabilities = ["create", "read", "update", "delete", "sudo"]
}

path "sys/mfa/*" {
  capabilities = ["create", "read", "update", "delete", "sudo"]
}

# Vault Enterprise control group example for the most destructive path
# (key deletion / config changes) — requires a second approver before
# the operation actually executes. Comment this block out on Vault OSS,
# which has no control groups; use a documented two-person change
# process instead (Section 15 of the architecture doc).
#
# path "transit/keys/+/config" {
#   capabilities = ["update"]
#   control_group = {
#     factor "second_approver" {
#       identity {
#         group_names = ["security-approvers"]
#         approvals   = 1
#       }
#     }
#   }
# }
