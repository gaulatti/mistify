"""Mistify MCP endpoint.

Only `sdk.py` imports the MCP SDK. The gate, OAuth proxy and tool registry do
not, and the transport reaches the app as an injected callable. See docs/mcp.md.
"""
