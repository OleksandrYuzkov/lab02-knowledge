"""Перелік інструментів MCP-сервера Obsidian: uv run python list_mcp_tools.py"""

import asyncio
import os

from dotenv import load_dotenv
from google.adk.tools.mcp_tool import McpToolset, StreamableHTTPConnectionParams

load_dotenv()


async def main() -> None:
    toolset = McpToolset(
        connection_params=StreamableHTTPConnectionParams(
            url=os.getenv("OBSIDIAN_MCP_URL", "http://127.0.0.1:27123/mcp/"),
            headers={"Authorization": f"Bearer {os.environ['OBSIDIAN_API_KEY']}"},
        )
    )
    for tool in await toolset.get_tools():
        print(f"{tool.name}: {(tool.description or '').splitlines()[0][:90]}")
    await toolset.close()


if __name__ == "__main__":
    asyncio.run(main())
