from mcp.server.fastmcp import FastMCP

# Creiamo il server MCP
mcp = FastMCP("ServerMatematico")


# I tool non sono più per LangChain, ma esposti via MCP
@mcp.tool()
def somma(a: float, b: float) -> float:
    """Calcola la somma tra due numeri."""
    return a + b


@mcp.tool()
def differenza(a: float, b: float) -> float:
    """Calcola la differenza tra due numeri."""
    return a - b


if __name__ == "__main__":
    # Avvia il server in modalità standard (stdio)
    mcp.run()
