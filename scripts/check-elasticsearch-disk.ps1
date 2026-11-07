$ErrorActionPreference = "Stop"

$json = docker compose exec -T elasticsearch curl `
    --fail --silent --show-error `
    --cacert /usr/share/elasticsearch/config/certs/ca.crt `
    --header "@/run/secrets/elasticsearch_healthcheck_header" `
    "https://localhost:9200/_nodes/stats/fs?filter_path=nodes.*.fs.total.total_in_bytes,nodes.*.fs.total.available_in_bytes"

if ($LASTEXITCODE -ne 0) {
    throw "Could not retrieve Elasticsearch disk statistics."
}

$data = $json | ConvertFrom-Json
$node = $data.nodes.PSObject.Properties | Select-Object -First 1
$fs = $node.Value.fs.total

$total = [double]$fs.total_in_bytes
$available = [double]$fs.available_in_bytes
$usedPercent = [math]::Round((($total - $available) / $total) * 100, 1)

Write-Host "Elasticsearch disk usage: $usedPercent%"

if ($usedPercent -ge 90) {
    Write-Error "CRITICAL: Elasticsearch disk usage is at least 90%."
}
elseif ($usedPercent -ge 80) {
    Write-Warning "WARNING: Elasticsearch disk usage is at least 80%."
}
else {
    Write-Host "OK: Disk usage is below the warning threshold."
}
