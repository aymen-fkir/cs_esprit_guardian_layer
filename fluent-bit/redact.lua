-- Mask credentials in every string of a record before it leaves Fluent Bit.

-- Lua patterns have no alternation, so the key rule is a list (matched on the lower-cased key).
local SECRET_KEYS = { "password", "passwd", "secret", "token", "authorization", "api[_%-]?key" }

local function is_secret_key(key)
  local lower = string.lower(tostring(key))
  for _, pattern in ipairs(SECRET_KEYS) do
    if string.find(lower, pattern) then
      return true
    end
  end
  return false
end

-- Lua patterns have no case-insensitive flag: find positions on a lower-cased copy,
-- then cut the original string at the same positions.
local function redact_password(s)
  local lower = string.lower(s)
  local parts, pos = {}, 1
  while true do
    local first, last, prefix = string.find(lower, '(password%s*[=:]%s*)"?[^%s",;]+"?', pos)
    if not first then
      break
    end
    parts[#parts + 1] = string.sub(s, pos, first - 1 + #prefix)
    parts[#parts + 1] = "[REDACTED]"
    pos = last + 1
  end
  parts[#parts + 1] = string.sub(s, pos)
  return table.concat(parts)
end

-- A compact JWS (3 parts) or JWE (5 parts): base64url segments of 10+ chars joined by dots.
-- Returning nil from a gsub callback keeps the original text.
local function mask_jwt(candidate)
  if string.find(candidate, "..", 1, true) then
    return nil
  end
  local count = 0
  for segment in string.gmatch(candidate, "[^.]+") do
    if #segment < 10 then
      return nil
    end
    count = count + 1
  end
  if count == 3 or count == 5 then
    return "[REDACTED_TOKEN]"
  end
  return nil
end

local function redact_string(s)
  s = string.gsub(s, "([Bb]earer%s+)[%w%-%._~%+/]+=*", "%1[REDACTED]")
  s = string.gsub(s, "([Bb]asic%s+)[%w%+/]+=*", "%1[REDACTED]")
  s = redact_password(s)
  s = string.gsub(s, "(://[^:/%s]+:)[^@/%s]+@", "%1[REDACTED]@")
  -- Dot-joined runs that start and end with a base64url char; mask_jwt decides.
  s = string.gsub(s, "[%w_%-]+[%w_%-%.]*[%w_%-]", mask_jwt)
  return s
end

local function redact_table(t)
  for key, value in pairs(t) do
    if type(value) == "table" then
      redact_table(value)
    elseif type(value) == "string" then
      if is_secret_key(key) then
        t[key] = "[REDACTED]"
      else
        t[key] = redact_string(value)
      end
    end
  end
end

function redact(tag, ts, record)
  redact_table(record)
  return 2, ts, record
end
