"""Mistify MCP endpoint.

`sdk.py` is the only module that imports the official `mcp` SDK, and it supplies
the JSON-RPC transport. The gate, bearer routing, OAuth proxy, limiter, tools and
metrics do not depend on the SDK. See docs/mcp.md.
"""
