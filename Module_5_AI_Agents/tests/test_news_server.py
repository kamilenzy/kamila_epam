"""Unit tests for Google News RSS parsing and MCP tools."""

from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from typing import Any

import httpx
import pytest

from mcp_servers import news_server


def _rss_item(
    title: str,
    article_id: str,
    *,
    published_at: datetime | None = None,
    publisher: str = "Example Publisher",
    description: str | None = None,
    link: str | None = None,
) -> str:
    """Build a test RSS item with provider-shaped metadata."""
    publication = published_at or datetime.now(timezone.utc) - timedelta(hours=2)
    description_xml = (
        f"<description><![CDATA[{description}]]></description>" if description else ""
    )
    article_url = link or f"https://news.google.com/rss/articles/{article_id}"
    return (
        "<item>"
        f"<title>{title}</title>"
        f"<link>{article_url}</link>"
        f'<guid isPermaLink="false">{article_id}</guid>'
        f"<pubDate>{format_datetime(publication)}</pubDate>"
        f'<source url="https://publisher.example">{publisher}</source>'
        f"{description_xml}"
        "</item>"
    )


def _rss_feed(*items: str) -> bytes:
    """Wrap RSS items in a valid Google News-style feed."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<rss version="2.0"><channel><title>Google News</title>'
        "<description>Headlines</description>"
        + "".join(items)
        + "</channel></rss>"
    ).encode("utf-8")


def _mock_http(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
) -> None:
    """Route server HTTP requests through an in-memory httpx transport."""
    original_async_client = httpx.AsyncClient

    def make_client(**kwargs: Any) -> httpx.AsyncClient:
        return original_async_client(
            transport=httpx.MockTransport(handler),
            **kwargs,
        )

    monkeypatch.setattr(news_server.httpx, "AsyncClient", make_client)


@pytest.mark.asyncio
async def test_get_latest_news_returns_headlines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Headline retrieval returns source metadata and an attribution."""
    content = _rss_feed(
        _rss_item(
            "Recent headline",
            "item-1",
            description="<ol><li>Related headline</li></ol>",
        )
    )
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=content, request=request)

    _mock_http(monkeypatch, handler)
    result = await news_server.get_latest_news(limit=5)

    assert result.status == "ok"
    assert result.articles[0].title == "Recent headline"
    assert result.articles[0].publisher == "Example Publisher"
    assert result.articles[0].description is None
    assert result.articles[0].description_generated is False
    assert result.articles[0].provider_attribution == "Google News RSS"
    assert result.articles[0].published_at.tzinfo == timezone.utc
    assert requests[0].url.params["ceid"] == "US:en"


@pytest.mark.asyncio
async def test_search_news_encodes_topic_and_locale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Topic search sends the query and selected locale to the RSS endpoint."""
    content = _rss_feed(_rss_item("AI research update", "ai-1"))
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=content, request=request)

    _mock_http(monkeypatch, handler)
    result = await news_server.search_news(
        "  artificial intelligence  ",
        limit=3,
        language="EN",
        country="us",
    )

    assert result.status == "ok"
    assert result.query == "artificial intelligence"
    assert result.articles[0].title == "AI research update"
    assert requests[0].url.path == "/rss/search"
    assert requests[0].url.params["q"] == "artificial intelligence"
    assert requests[0].url.params["hl"] == "en-US"


@pytest.mark.asyncio
async def test_get_latest_news_supports_category(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A category selects its Google News topic feed."""
    content = _rss_feed(_rss_item("Technology update", "tech-1"))
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=content, request=request)

    _mock_http(monkeypatch, handler)
    result = await news_server.get_latest_news(category="technology")

    assert result.status == "ok"
    assert requests[0].url.path == "/rss/headlines/section/topic/TECHNOLOGY"
    assert result.category == "technology"


@pytest.mark.asyncio
async def test_empty_feed_returns_no_articles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid empty feed produces an explicit empty-result message."""
    _mock_http(
        monkeypatch,
        lambda request: httpx.Response(200, content=_rss_feed(), request=request),
    )

    result = await news_server.get_latest_news()

    assert result.status == "ok"
    assert result.articles == []
    assert result.message == "No recent articles were returned."


@pytest.mark.asyncio
async def test_duplicate_articles_are_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated GUIDs or article URLs are returned only once."""
    duplicate = _rss_item("Repeated headline", "duplicate-1")
    _mock_http(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            content=_rss_feed(duplicate, duplicate),
            request=request,
        ),
    )

    result = await news_server.get_latest_news()

    assert len(result.articles) == 1


@pytest.mark.asyncio
async def test_missing_article_description_is_not_generated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing RSS descriptions remain missing rather than being invented."""
    _mock_http(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            content=_rss_feed(_rss_item("Headline without description", "no-desc")),
            request=request,
        ),
    )

    result = await news_server.get_latest_news()

    assert result.articles[0].description is None
    assert result.articles[0].description_source is None
    assert result.articles[0].description_generated is False


@pytest.mark.asyncio
async def test_invalid_input_is_rejected() -> None:
    """Out-of-range limits and blank topics fail request validation."""
    with pytest.raises(ValueError):
        await news_server.get_latest_news(limit=21)
    with pytest.raises(ValueError):
        await news_server.search_news("   ")


@pytest.mark.asyncio
async def test_malformed_rss_returns_structured_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed XML produces an explicit structured response error."""
    _mock_http(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            content=b"<rss><channel><item>",
            request=request,
        ),
    )

    result = await news_server.get_latest_news()

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "malformed_rss"


@pytest.mark.asyncio
async def test_http_timeout_returns_structured_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Timeouts are returned after one provider attempt for MCP-layer recovery."""
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("request timed out", request=request)

    _mock_http(monkeypatch, handler)
    result = await news_server.get_latest_news()

    assert attempts == news_server.MAX_RETRIES + 1
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "timeout"


@pytest.mark.asyncio
async def test_http_service_failure_returns_structured_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient service errors are surfaced for the bounded MCP-layer retry."""
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, request=request)

    _mock_http(monkeypatch, handler)
    result = await news_server.get_latest_news()

    assert attempts == news_server.MAX_RETRIES + 1
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "temporary_upstream_failure"


@pytest.mark.asyncio
async def test_http_429_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rate-limit responses are returned immediately without retrying."""
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, request=request)

    _mock_http(monkeypatch, handler)
    result = await news_server.get_latest_news()

    assert attempts == 1
    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "rate_limited"


@pytest.mark.asyncio
async def test_http_429_preserves_retry_after_hint_for_mcp_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "3"},
            request=request,
        )

    _mock_http(monkeypatch, handler)
    result = await news_server.get_latest_news()

    assert result.status == "error"
    assert result.error is not None
    assert result.error.code == "rate_limited"
    assert result.error.retry_after_seconds == 3
