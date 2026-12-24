"""Семантичний пошук (Chroma) проти повнотекстового (Obsidian MCP search_simple).

Запуск: uv run python compare_search.py "запит" ...
"""

import asyncio
import json
import os
import sys

import httpx2
from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

load_dotenv()

from app.kb.tools import build_tools  # noqa: E402


async def fulltext(session: ClientSession, query: str) -> list[str]:
    result = await session.call_tool("search_simple", {"query": query})
    text = "".join(getattr(part, "text", "") for part in result.content)
    try:
        items = json.loads(text)
    except json.JSONDecodeError:
        return [text[:100]]
    return [f"{i['filename']} (score {i.get('score', 0):.2f})" for i in items]


async def main() -> None:
    kb = build_tools()
    url = os.getenv("OBSIDIAN_MCP_URL", "http://127.0.0.1:27123/mcp/")
    headers = {"Authorization": f"Bearer {os.environ['OBSIDIAN_API_KEY']}"}
    async with (
        httpx2.AsyncClient(headers=headers, timeout=30) as http,
        streamable_http_client(url, http_client=http) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        for query in sys.argv[1:]:
            print(f"\nQUERY: {query}")
            print("  semantic (Chroma):")
            for hit in kb.store.search(query, 4):
                mark = "+" if hit.distance <= kb.max_distance else "-"
                print(f"    {mark} {hit.distance:.3f}  {hit.path} > {hit.heading}")
            found = await fulltext(session, query)
            print(f"  full-text (Obsidian MCP search_simple): {len(found)} files")
            for line in found[:4]:
                print(f"    {line}")


if __name__ == "__main__":
    asyncio.run(main())
