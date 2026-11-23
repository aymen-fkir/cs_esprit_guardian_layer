-- Turn tailed Docker json-file and Airflow task-log records into the OpenSearch shape.
-- JSON lines are merged by the `parser` filter (5.2.0's LuaJIT has no cjson), which
-- runs between stash_metadata and the enrich_* functions.

-- First match wins, on the compose service name.
local ROUTES = {
  { "^kafka", "kafka" },
  { "^jobmanager$", "flink" },
  { "^taskmanager$", "flink" },
  { "^job%-submitter$", "flink" },
  { "^airflow", "airflow" },
  { "^mlflow", "mlflow" },
  { "^triton", "triton" },
  { "^action%-taker$", "guardian" },
  { "^device%-metadata%-producer$", "guardian" },
  { "^twin", "guardian" },
  { "^guardian", "guardian" },
}

local LEVELS = { DEBUG = true, INFO = true, WARNING = true, ERROR = true, CRITICAL = true }
local LEVEL_ALIASES = { WARN = "WARNING", FATAL = "CRITICAL" }
local PRIVATE_KEYS = { "_fb_container", "_fb_service", "_fb_project", "_fb_time", "_fb_log_path" }

local function index_group(service)
  for _, route in ipairs(ROUTES) do
    if string.find(service, route[1]) then
      return route[2]
    end
  end
  return "other"
end

local function json_level(record)
  local raw = record["level"] or record["levelname"]
  if type(raw) ~= "string" then
    return nil
  end
  local level = string.upper(raw)
  level = LEVEL_ALIASES[level] or level
  if LEVELS[level] then
    return level
  end
  return nil
end

local function keyword_level(message)
  local upper = string.upper(message)
  if string.find(upper, "CRITICAL", 1, true) or string.find(upper, "FATAL", 1, true) then
    return "CRITICAL"
  elseif string.find(upper, "ERROR", 1, true) then
    return "ERROR"
  elseif string.find(upper, "WARN", 1, true) then
    return "WARNING"
  end
  return "INFO"
end

local function iso_utc(ts)
  local sec = math.floor(ts)
  local millis = math.floor((ts - sec) * 1000)
  return os.date("!%Y-%m-%dT%H:%M:%S", sec) .. string.format(".%03dZ", millis)
end

-- Sets message, level and environment, and removes the raw and private keys.
-- Runs after the metadata keys are set from our private copies, so app JSON cannot override them.
local function finish(record)
  local message = record["message"]
  if message == nil then
    message = string.gsub(record["log"] or "", "[\r\n]+$", "")
  end
  message = tostring(message)
  record["message"] = message
  record["level"] = json_level(record) or keyword_level(message)
  record["environment"] = os.getenv("GUARDIAN_ENVIRONMENT")
  record["timestamp"] = nil
  record["log"] = nil
  record["attrs"] = nil
  record["stream"] = nil
  record["time"] = nil
  for _, key in ipairs(PRIVATE_KEYS) do
    record[key] = nil
  end
  return record
end

-- Runs before the JSON parser filter: an app JSON key named attrs, time or log_path
-- would overwrite ours there, so copy our metadata to private keys first.
function stash_metadata(tag, ts, record)
  local attrs = record["attrs"]
  if type(attrs) == "table" then
    record["_fb_container"] = attrs["tag"]
    record["_fb_service"] = attrs["com.docker.compose.service"]
    record["_fb_project"] = attrs["com.docker.compose.project"]
  end
  record["_fb_time"] = record["time"]
  record["_fb_log_path"] = record["log_path"]
  record["attrs"] = nil
  record["log_path"] = nil
  return 2, ts, record
end

function enrich_docker(tag, ts, record)
  local service = record["_fb_service"]
  -- Unlabelled lines (no attrs), other compose projects and our own logs are dropped.
  if service == nil or service == "fluent-bit"
      or record["_fb_project"] ~= os.getenv("GUARDIAN_COMPOSE_PROJECT") then
    return -1, ts, record
  end
  local group = index_group(service)
  -- Docker's own RFC 3339 UTC text; the docker parser's Time_Format has no zone, so
  -- reformatting the parsed time could shift it.
  record["@timestamp"] = record["_fb_time"] or iso_utc(ts)
  record["service"] = service
  record["container_name"] = record["_fb_container"] or service
  record["index_group"] = group
  record["index_prefix"] = "logs-" .. group
  return 2, ts, finish(record)
end

function enrich_airflow(tag, ts, record)
  local path = record["_fb_log_path"] or ""
  -- `.-` lets a mapped task's map_index=N/ sit between task_id and attempt.
  local dag_id, run_id, task_id, attempt =
    string.match(path, "dag_id=([^/]+)/run_id=([^/]+)/task_id=([^/]+)/.-attempt=(%d+)%.log$")
  if dag_id then
    record["dag_id"] = dag_id
    record["run_id"] = run_id
    record["task_id"] = task_id
    record["try_number"] = tonumber(attempt)
  end
  record["@timestamp"] = iso_utc(ts)
  record["service"] = "airflow-task"
  record["index_group"] = "airflow"
  record["index_prefix"] = "logs-airflow"
  return 2, ts, finish(record)
end
