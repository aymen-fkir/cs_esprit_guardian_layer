-- Turn tailed Docker json-file and Airflow task-log records into the OpenSearch shape.
-- JSON log lines are decoded here: 5.2.0's LuaJIT has no cjson, and the `parser`
-- filter merges app keys into the record next to ours, leaving duplicate keys whose
-- winner is undocumented. Decoding in Lua lets the metadata explicitly win.

-- First match wins, on the compose service name.
local ROUTES = {
  { "^kafka", "kafka" },
  { "^jobmanager$", "flink" },
  { "^taskmanager$", "flink" },
  { "^job%-submitter$", "flink" },
  { "^raw%-ingestor%-submitter$", "flink" },
  { "^static%-check%-submitter$", "flink" },
  { "^model%-inference%-submitter$", "flink" },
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
local ESCAPES = { ['"'] = '"', ["\\"] = "\\", ["/"] = "/", b = "\b", f = "\f", n = "\n", r = "\r", t = "\t" }

-- Minimal JSON decoder. Each decode_* takes (text, pos) and returns (value, next_pos),
-- or nil on malformed input, in which case the line is kept as plain text.
-- A Lua error in a filter makes Fluent Bit ship the whole chunk raw, so nesting is
-- capped (deeper lines are plain text) and build() also runs the decoder under pcall.
local MAX_DEPTH = 64
local decode_value

local function skip_space(s, pos)
  return string.find(s, "[^ \t\r\n]", pos) or #s + 1
end

local function utf8_char(code)
  if code < 0x80 then
    return string.char(code)
  elseif code < 0x800 then
    return string.char(0xC0 + math.floor(code / 0x40), 0x80 + code % 0x40)
  elseif code < 0x10000 then
    return string.char(0xE0 + math.floor(code / 0x1000), 0x80 + math.floor(code / 0x40) % 0x40, 0x80 + code % 0x40)
  end
  return string.char(0xF0 + math.floor(code / 0x40000), 0x80 + math.floor(code / 0x1000) % 0x40,
    0x80 + math.floor(code / 0x40) % 0x40, 0x80 + code % 0x40)
end

-- \uXXXX, joining a UTF-16 surrogate pair into one code point.
local function decode_unicode(s, pos)
  -- Exactly four hex digits: tonumber alone accepts forms like "-001" or " 041".
  local hex = string.match(s, "^%x%x%x%x", pos)
  if not hex then
    return nil
  end
  local code = tonumber(hex, 16)
  if code >= 0xD800 and code <= 0xDBFF and string.sub(s, pos + 4, pos + 5) == "\\u" then
    local low_hex = string.match(s, "^%x%x%x%x", pos + 6)
    local low = low_hex and tonumber(low_hex, 16)
    if low and low >= 0xDC00 and low <= 0xDFFF then
      return utf8_char(0x10000 + (code - 0xD800) * 0x400 + (low - 0xDC00)), pos + 10
    end
  end
  return utf8_char(code), pos + 4
end

local function decode_string(s, pos)
  local parts = {}
  pos = pos + 1
  while true do
    local stop = string.find(s, '["\\]', pos)
    if not stop then
      return nil
    end
    parts[#parts + 1] = string.sub(s, pos, stop - 1)
    if string.sub(s, stop, stop) == '"' then
      return table.concat(parts), stop + 1
    end
    local esc = string.sub(s, stop + 1, stop + 1)
    if esc == "u" then
      local char, next_pos = decode_unicode(s, stop + 2)
      if not char then
        return nil
      end
      parts[#parts + 1] = char
      pos = next_pos
    elseif ESCAPES[esc] then
      parts[#parts + 1] = ESCAPES[esc]
      pos = stop + 2
    else
      return nil
    end
  end
end

local function decode_object(s, pos, depth)
  local result = {}
  pos = skip_space(s, pos + 1)
  if string.sub(s, pos, pos) == "}" then
    return result, pos + 1
  end
  while true do
    if string.sub(s, pos, pos) ~= '"' then
      return nil
    end
    local key, value
    key, pos = decode_string(s, pos)
    if not key then
      return nil
    end
    pos = skip_space(s, pos)
    if string.sub(s, pos, pos) ~= ":" then
      return nil
    end
    value, pos = decode_value(s, skip_space(s, pos + 1), depth)
    if not pos then
      return nil
    end
    result[key] = value
    pos = skip_space(s, pos)
    local sep = string.sub(s, pos, pos)
    if sep == "}" then
      return result, pos + 1
    elseif sep ~= "," then
      return nil
    end
    pos = skip_space(s, pos + 1)
  end
end

local function decode_array(s, pos, depth)
  local result = {}
  pos = skip_space(s, pos + 1)
  if string.sub(s, pos, pos) == "]" then
    return result, pos + 1
  end
  while true do
    local value
    value, pos = decode_value(s, pos, depth)
    if not pos then
      return nil
    end
    result[#result + 1] = value
    pos = skip_space(s, pos)
    local sep = string.sub(s, pos, pos)
    if sep == "]" then
      return result, pos + 1
    elseif sep ~= "," then
      return nil
    end
    pos = skip_space(s, pos + 1)
  end
end

local LITERALS = { ["true"] = true, ["false"] = false }

-- Returns (value, next_pos); JSON null decodes to nil with a valid next_pos.
decode_value = function(s, pos, depth)
  local c = string.sub(s, pos, pos)
  if (c == "{" or c == "[") and depth >= MAX_DEPTH then
    return nil
  elseif c == "{" then
    return decode_object(s, pos, depth + 1)
  elseif c == "[" then
    return decode_array(s, pos, depth + 1)
  elseif c == '"' then
    return decode_string(s, pos)
  end
  local word = string.match(s, "^%a+", pos)
  if word == "null" then
    return nil, pos + 4
  elseif word and LITERALS[word] ~= nil then
    return LITERALS[word], pos + #word
  end
  local number = string.match(s, "^-?%d+%.?%d*[eE]?[-+]?%d*", pos)
  if number and tonumber(number) then
    return tonumber(number), pos + #number
  end
  return nil
end

-- The line's JSON object, or nil when it is not exactly one JSON object.
local function decode_line(text)
  local pos = skip_space(text, 1)
  if string.sub(text, pos, pos) ~= "{" then
    return nil
  end
  local value, next_pos = decode_object(text, pos, 1)
  if not next_pos or skip_space(text, next_pos) <= #text then
    return nil
  end
  return value
end

local function index_group(service)
  for _, route in ipairs(ROUTES) do
    if string.find(service, route[1]) then
      return route[2]
    end
  end
  return "other"
end

local function json_level(app)
  local raw = app["level"] or app["levelname"]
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

-- A fresh record: the app's JSON keys first, then the metadata, so the metadata wins.
-- Raw keys (log, attrs, stream, time) are never copied from the tailed record.
local function build(raw_log, meta)
  local text = string.gsub(raw_log or "", "[\r\n]+$", "")
  -- On any decoder error the line is plain text; the record keeps its metadata.
  local ok, decoded = pcall(decode_line, text)
  local app = (ok and type(decoded) == "table") and decoded or {}
  local out = {}
  for key, value in pairs(app) do
    out[key] = value
  end
  for _, key in ipairs({ "log", "attrs", "stream", "time", "timestamp", "log_path" }) do
    out[key] = nil
  end
  for key, value in pairs(meta) do
    out[key] = value
  end
  local message = app["message"]
  if message == nil then
    message = text
  end
  out["message"] = tostring(message)
  out["level"] = json_level(app) or keyword_level(out["message"])
  out["environment"] = os.getenv("GUARDIAN_ENVIRONMENT")
  return out
end

function enrich_docker(tag, ts, record)
  local attrs = record["attrs"]
  if type(attrs) ~= "table" then
    return -1, ts, record
  end
  local service = attrs["com.docker.compose.service"]
  -- Unlabelled lines, other compose projects and our own logs are dropped.
  if type(service) ~= "string" or service == "fluent-bit"
      or attrs["com.docker.compose.project"] ~= os.getenv("GUARDIAN_COMPOSE_PROJECT") then
    return -1, ts, record
  end
  local group = index_group(service)
  local container = attrs["tag"]
  if type(container) ~= "string" then
    container = service
  end
  return 2, ts, build(record["log"], {
    -- Docker's own RFC 3339 UTC text; the docker parser's Time_Format has no zone, so
    -- reformatting the parsed time could shift it.
    ["@timestamp"] = record["time"] or iso_utc(ts),
    service = service,
    container_name = container,
    index_group = group,
    index_prefix = "logs-" .. group,
  })
end

function enrich_airflow(tag, ts, record)
  local meta = {
    ["@timestamp"] = iso_utc(ts),
    service = "airflow-task",
    index_group = "airflow",
    index_prefix = "logs-airflow",
  }
  -- `.-` lets a mapped task's map_index=N/ sit between task_id and attempt.
  local dag_id, run_id, task_id, attempt = string.match(record["log_path"] or "",
    "dag_id=([^/]+)/run_id=([^/]+)/task_id=([^/]+)/.-attempt=(%d+)%.log$")
  if dag_id then
    meta["dag_id"] = dag_id
    meta["run_id"] = run_id
    meta["task_id"] = task_id
    meta["try_number"] = tonumber(attempt)
  end
  return 2, ts, build(record["log"], meta)
end
