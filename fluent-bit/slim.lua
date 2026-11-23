-- The Elasticsearch copy feeds the Grafana guardian-logs dashboard, which reads only these fields.
function slim_for_elasticsearch(tag, ts, record)
  local slim = {
    ["@timestamp"] = record["@timestamp"],
    level = record["level"],
    logger = record["container_name"],
    message = record["message"],
  }
  return 2, ts, slim
end
