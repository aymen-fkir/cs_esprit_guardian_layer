# Write-only rotator for Supabase PostgreSQL service role credentials
path "secret/data/supabase_db_roles/*"     { capabilities = ["create", "update"] }
path "secret/metadata/supabase_db_roles/*" { capabilities = ["read", "list"] }
