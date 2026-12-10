group "default" {
  targets = ["twin-mcp"]
}

target "twin-mcp" {
  context    = "."
  dockerfile = "container/Dockerfile.twin-mcp"
  tags       = ["guardian-twin-mcp:local"]
}
