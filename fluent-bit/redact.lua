-- Mask credentials in every value of a record before it leaves Fluent Bit.

-- Lua patterns have no alternation, so the secret-key rule is a list. It is used both
-- for record keys and for `key=value` / `'key': 'value'` text inside strings.
local SECRET_KEYS = { "password", "passwd", "pwd", "secret", "token", "authorization", "api[_%-]?key" }

local function is_secret_key(key)
  if type(key) ~= "string" then
    return false
  end
  local lower = string.lower(key)
  for _, pattern in ipairs(SECRET_KEYS) do
    if string.find(lower, pattern) then
      return true
    end
  end
  return false
end

-- End (inclusive) of the value starting at `pos`: a quoted value runs to its closing
-- quote, so a space inside it cannot leak the rest; a bare one stops at a delimiter.
local function value_end(s, pos)
  local quote = string.match(s, "^\\?([\"'])", pos)
  if quote then
    local open = string.find(s, quote, pos, true)
    local close = string.find(s, quote, open + 1, true)
    return open, (close or #s + 1) - 1
  end
  local bare = string.match(s, "^[^%s,;'\"}&]+", pos)
  if bare then
    return pos - 1, pos + #bare - 1
  end
  return nil
end

-- Mask the value after `<secret key>[optional quote] = or : `. Lua patterns have no
-- case-insensitive flag, so positions are found on a lower-cased copy of the same length.
local function redact_key_values(s, key_pattern)
  local lower = string.lower(s)
  local finder = key_pattern .. "[%w_%-]*\\?[\"']?%s*[=:]%s*"
  local parts, pos = {}, 1
  while true do
    local first, last = string.find(lower, finder, pos)
    if not first then
      break
    end
    local keep_to, value_last = value_end(s, last + 1)
    if not keep_to then
      parts[#parts + 1] = string.sub(s, pos, last)
    else
      parts[#parts + 1] = string.sub(s, pos, keep_to)
      parts[#parts + 1] = "[REDACTED]"
      last = value_last
    end
    pos = last + 1
  end
  parts[#parts + 1] = string.sub(s, pos)
  return table.concat(parts)
end

-- A compact JWS (3 parts) or JWE (5 parts): base64url segments of 10+ chars joined by dots,
-- the first being a base64url JSON header (`{"` encodes to `eyJ`), so dotted names such as
-- module paths and host names are kept. Returning nil from a gsub callback keeps the text.
local function mask_jwt(candidate)
  if string.sub(candidate, 1, 3) ~= "eyJ" or string.find(candidate, "..", 1, true) then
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
  s = string.gsub(s, "([Bb][Ee][Aa][Rr][Ee][Rr]%s+)[%w%-%._~%+/]+=*", "%1[REDACTED]")
  s = string.gsub(s, "([Bb]asic%s+)[%w%+/]+=*", "%1[REDACTED]")
  for _, key_pattern in ipairs(SECRET_KEYS) do
    s = redact_key_values(s, key_pattern)
  end
  s = string.gsub(s, "(://[^:/%s]+:)[^@/%s]+@", "%1[REDACTED]@")
  -- Dot-joined runs that start and end with a base64url char; mask_jwt decides.
  s = string.gsub(s, "[%w_%-]+[%w_%-%.]*[%w_%-]", mask_jwt)
  return s
end

local function redact_table(t)
  for key, value in pairs(t) do
    -- A secret key hides its whole value, whatever the type (table, array, number).
    if is_secret_key(key) then
      t[key] = "[REDACTED]"
    elseif type(value) == "table" then
      redact_table(value)
    elseif type(value) == "string" then
      t[key] = redact_string(value)
    end
  end
end

function redact(tag, ts, record)
  redact_table(record)
  return 2, ts, record
end
