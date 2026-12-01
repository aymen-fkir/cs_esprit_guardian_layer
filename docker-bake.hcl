group "default" {
  targets = ["twin-mcp"]
}

target "twin-mcp" {
  context    = "mocks/twin"
  dockerfile = "Dockerfile.mcp"
  tags       = ["guardian-twin-mcp:local"]
}
