"""MCP news server tests using a local mock RSS endpoint."""

import json
import threading
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from utils.mcp_client import MCPClient


def _rss_response(title: str, article_id: str) -> bytes:
    """Return one valid recent Google News-shaped item."""
    published = format_datetime(datetime.now(timezone.utc) - timedelta(hours=1))
    body = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<rss version="2.0"><channel><title>Google News</title>'
        "<description>Headlines</description>"
        "<item>"
        f"<title>{title}</title>"
        f"<link>https://news.google.com/rss/articles/{article_id}</link>"
        f'<guid isPermaLink="false">{article_id}</guid>'
        f"<pubDate>{published}</pubDate>"
        '<source url="https://publisher.example">Example Publisher</source>'
        "</item></channel></rss>"
    )
    return body.encode("utf-8")


@pytest.mark.asyncio
async def test_news_mcp_initializes_discovers_and_invokes_tools(
    tmp_path: Path,
) -> None:
    """The actual news server exposes and executes both tools over stdio."""
    class GoogleNewsMockHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed_request = urlsplit(self.path)
            if parsed_request.path == "/rss/search":
                query = parse_qs(parsed_request.query).get("q", [""])[0]
                payload = _rss_response(f"Search result for {query}", "search-1")
            elif parsed_request.path == "/rss":
                payload = _rss_response("Latest test headline", "latest-1")
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/rss+xml")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    with ThreadingHTTPServer(("127.0.0.1", 0), GoogleNewsMockHandler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        config_path = tmp_path / "servers.json"
        config_path.write_text(
            json.dumps(
                {
                    "servers": {
                        "news": {
                            "command": "${PYTHON}",
                            "args": ["-m", "mcp_servers.news_server"],
                            "cwd": ".",
                            "env": {
                                "GOOGLE_NEWS_RSS_BASE_URL": (
                                    f"http://127.0.0.1:{server.server_port}"
                                )
                            },
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        client = MCPClient("news", config_path=config_path, timeout_seconds=10)

        try:
            async with client.connect():
                tools = await client.list_tools()
                assert {tool.name for tool in tools} == {
                    "get_latest_news",
                    "search_news",
                }

                latest = await client.call_tool(
                    "get_latest_news",
                    {"limit": 5},
                )
                assert latest["status"] == "ok"
                assert latest["articles"][0]["title"] == "Latest test headline"

                search = await client.call_tool(
                    "search_news",
                    {"topic": "artificial intelligence", "limit": 5},
                )
                assert search["status"] == "ok"
                assert (
                    search["articles"][0]["title"]
                    == "Search result for artificial intelligence"
                )
        finally:
            server.shutdown()
            thread.join(timeout=2)
