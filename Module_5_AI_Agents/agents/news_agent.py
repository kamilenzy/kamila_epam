"""Deterministic news agent backed exclusively by the News MCP server."""

import logging
import re
from collections.abc import Mapping
from datetime import datetime
from time import perf_counter
from typing import Any, Callable, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from agents.base_agent import (
    AgentErrorDetails,
    AgentResult,
    AgentStatus,
    AgentTask,
    BaseAgent,
)
from utils.cache import InMemoryToolCache
from utils.mcp_client import (
    MCPClient,
    MCPClientConnectionError,
    MCPClientError,
    MCPClientTimeoutError,
    MCPToolCallError,
)

logger = logging.getLogger(__name__)

NewsTaskType = Literal["latest_headlines", "topic_search", "category_news"]
PROVIDER_LIMITATION_WARNING = (
    "Google News RSS is limited by its notice to personal, non-commercial "
    "feed-reader use; mentor approval is pending."
)
METADATA_ONLY_NOTICE = (
    "RSS metadata only; article bodies were not read or independently verified."
)


class NewsTask(AgentTask):
    """Validated latest-headline, topic-search, or category request."""

    task_type: NewsTaskType = "latest_headlines"
    topic: str | None = Field(default=None, min_length=1, max_length=100)
    category: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,32}$")
    limit: int = Field(default=5, ge=1, le=20)
    language: str = Field(default="en", pattern=r"^[A-Za-z]{2}$")
    country: str = Field(default="US", pattern=r"^[A-Za-z]{2}$")
    refresh: bool = False

    @field_validator("topic", "category")
    @classmethod
    def normalize_optional_query(cls, value: str | None) -> str | None:
        """Normalize optional query fields and reject whitespace-only values."""
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("Query values must not be blank.")
        return value

    @field_validator("language")
    @classmethod
    def normalize_language(cls, value: str) -> str:
        """Normalize the two-letter language code."""
        return value.lower()

    @field_validator("country")
    @classmethod
    def normalize_country(cls, value: str) -> str:
        """Normalize the two-letter country code."""
        return value.upper()

    @model_validator(mode="after")
    def validate_query_for_task(self) -> "NewsTask":
        """Require the query field needed by the selected news operation."""
        if self.task_type == "topic_search" and not self.topic:
            raise ValueError("A topic is required for topic search.")
        if self.task_type == "category_news" and not self.category:
            raise ValueError("A category is required for category retrieval.")
        if self.task_type == "latest_headlines" and (self.topic or self.category):
            raise ValueError("Latest headlines do not accept a topic or category.")
        if self.task_type == "topic_search" and self.category:
            raise ValueError("Topic search does not accept a category.")
        if self.task_type == "category_news" and self.topic:
            raise ValueError("Category retrieval does not accept a topic.")
        return self


class _NewsArticle(BaseModel):
    """Validated RSS article metadata; article text remains untrusted."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    title: str = Field(min_length=1)
    publisher: str | None = None
    published_at: datetime
    article_url: str = Field(pattern=r"^https://news\.google\.com/\S+$")
    description: str | None = None
    description_source: str | None = None
    description_generated: Literal[False]
    provider_attribution: str = Field(min_length=1)
    content_is_untrusted: Literal[True]

    @field_validator("title")
    @classmethod
    def reject_blank_title(cls, value: str) -> str:
        """Reject an empty title after trimming whitespace."""
        normalized = value.strip()
        if not normalized:
            raise ValueError("Article title must not be blank.")
        return normalized

    @field_validator("published_at")
    @classmethod
    def require_aware_publication_date(cls, value: datetime) -> datetime:
        """Require a timezone-aware publication timestamp."""
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Article publication timestamp must include a timezone.")
        return value


class _NewsResponse(BaseModel):
    """Validated structured result returned by the News MCP server."""

    model_config = ConfigDict(extra="ignore")

    status: Literal["ok", "error"]
    provider: str = Field(min_length=1)
    feed_url: str = Field(min_length=1)
    retrieved_at: datetime
    query: str | None = None
    category: str | None = None
    articles: list[_NewsArticle]
    message: str | None = None
    error: dict[str, Any] | None = None


class NewsAgent(BaseAgent):
    """Fetch and format RSS metadata without generating article summaries."""

    def __init__(
        self,
        *,
        client_factory: Callable[[str], MCPClient] | None = None,
        cache: InMemoryToolCache | None = None,
    ) -> None:
        """Configure the reusable News MCP client factory."""
        super().__init__(
            name="News Agent",
            role="News specialist",
            description="Retrieves and formats recent Google News RSS metadata via MCP.",
            capabilities=("latest_headlines", "topic_search", "category_news"),
        )
        self.tool_cache = cache or InMemoryToolCache()
        self._client_factory = client_factory or (
            lambda server: MCPClient(server, cache=self.tool_cache)
        )

    async def execute(
        self, task: AgentTask | Mapping[str, Any]
    ) -> AgentResult:
        """Select and call the appropriate discovered News MCP tool."""
        started_at = perf_counter()
        task_id = _task_id(task)
        tools_invoked: list[str] = []
        try:
            news_task = _validate_task(task)
            task_id = news_task.task_id
        except (ValidationError, TypeError, ValueError):
            return self.make_result(
                task_id=task_id,
                execution_status="error",
                response="The news request is invalid. Check its task type and parameters.",
                started_at=started_at,
                error_details=AgentErrorDetails(
                    code="invalid_task",
                    message="News task parameters did not pass validation.",
                ),
            )

        tool_name = (
            "search_news"
            if news_task.task_type == "topic_search"
            else "get_latest_news"
        )
        arguments: dict[str, Any] = {
            "limit": news_task.limit,
            "language": news_task.language,
            "country": news_task.country,
        }
        if news_task.task_type == "topic_search":
            arguments["topic"] = news_task.topic
        elif news_task.task_type == "category_news":
            arguments["category"] = news_task.category

        try:
            client = self._client_factory("news")
            raw_response = (
                client.cached_tool_result(
                    tool_name, arguments, bypass_cache=news_task.refresh
                )
                if isinstance(client, MCPClient)
                else None
            )
            if raw_response is None:
                async with client.connect() as connected_client:
                    client = connected_client
                    available_tools = await connected_client.list_tools()
                    if tool_name not in _tool_names(available_tools):
                        return self._service_error(
                            task_id,
                            started_at,
                            tools_invoked,
                            "missing_tool",
                            "The news service is missing the required MCP tool.",
                        )
                    try:
                        if isinstance(connected_client, MCPClient):
                            raw_response = await connected_client.call_tool(
                                tool_name,
                                arguments,
                                bypass_cache=news_task.refresh,
                            )
                        else:
                            raw_response = await connected_client.call_tool(tool_name, arguments)
                    finally:
                        if _tool_was_invoked(connected_client):
                            tools_invoked.append(tool_name)
            if not isinstance(raw_response, Mapping):
                raise ValueError("News tool result must be an object.")
            if raw_response.get("status") == "error":
                error = raw_response.get("error")
                error_code = (
                    error.get("code")
                    if isinstance(error, Mapping)
                    and isinstance(error.get("code"), str)
                    else "provider_error"
                )
                error_message = (
                    error.get("message")
                    if isinstance(error, Mapping)
                    and isinstance(error.get("message"), str)
                    else "The news provider could not complete the request."
                )
                return self.make_result(
                    task_id=task_id,
                    execution_status="error",
                    response=error_message,
                    started_at=started_at,
                    structured_data={"provider": raw_response.get("provider")},
                    source_attribution=(
                        [raw_response["provider"]]
                        if isinstance(raw_response.get("provider"), str)
                        else []
                    ),
                    warnings=[PROVIDER_LIMITATION_WARNING],
                    error_details=AgentErrorDetails(
                        code=error_code, message=error_message
                    ),
                    tools_invoked=tools_invoked,
                )
            response = _NewsResponse.model_validate(raw_response)
            result = self._news_result(
                news_task, response, started_at, tools_invoked
            )
            if (
                result.execution_status == "success"
                and response.articles
                and not bool(getattr(client, "last_call_was_cached", False))
            ):
                store = getattr(client, "cache_validated_result", None)
                if callable(store):
                    store(tool_name, arguments, raw_response)
            return result
        except MCPClientTimeoutError:
            return self._service_error(
                task_id,
                started_at,
                tools_invoked,
                "timeout",
                "The news service did not respond in time.",
            )
        except MCPClientConnectionError:
            return self._service_error(
                task_id,
                started_at,
                tools_invoked,
                "connection_error",
                "Could not connect to the news service.",
            )
        except MCPToolCallError as exc:
            return self._service_error(
                task_id,
                started_at,
                tools_invoked,
                exc.error_code,
                "The news service could not complete the request.",
            )
        except MCPClientError:
            return self._service_error(
                task_id,
                started_at,
                tools_invoked,
                "mcp_error",
                "The news service returned an invalid MCP response.",
            )
        except ValidationError:
            return self._service_error(
                task_id,
                started_at,
                tools_invoked,
                "malformed_response",
                "The news service returned incomplete or malformed article metadata.",
            )
        except TimeoutError:
            return self._service_error(
                task_id,
                started_at,
                tools_invoked,
                "timeout",
                "The news service did not respond in time.",
            )
        except ValueError:
            return self._service_error(
                task_id,
                started_at,
                tools_invoked,
                "malformed_response",
                "The news service returned incomplete or malformed article metadata.",
            )
        except Exception:
            logger.error("Unexpected News Agent execution failure.")
            return self._service_error(
                task_id,
                started_at,
                tools_invoked,
                "unexpected_error",
                "An unexpected error occurred while retrieving news.",
            )

    def _news_result(
        self,
        task: NewsTask,
        result: _NewsResponse,
        started_at: float,
        tools_invoked: list[str],
    ) -> AgentResult:
        """Format validated article metadata while preserving provider attribution."""
        warnings = [PROVIDER_LIMITATION_WARNING, METADATA_ONLY_NOTICE]
        if not result.articles:
            return self.make_result(
                task_id=task.task_id,
                execution_status="no_results",
                response=f"No recent articles were returned from {result.provider}.",
                started_at=started_at,
                structured_data={
                    "provider": result.provider,
                    "feed_url": result.feed_url,
                    "retrieved_at": result.retrieved_at.isoformat(),
                    "query": result.query,
                    "category": result.category,
                    "articles": [],
                    "content_is_untrusted": True,
                },
                source_attribution=[result.provider],
                warnings=warnings,
                tools_invoked=tools_invoked,
            )

        publisher_missing = any(
            article.publisher is None for article in result.articles
        )
        if publisher_missing:
            warnings.append(
                "Publisher metadata was unavailable for one or more articles."
            )
        articles_data = [
            article.model_dump(mode="json") for article in result.articles
        ]
        lines: list[str] = []
        for index, article in enumerate(result.articles, start=1):
            lines.extend(
                [
                    f"{index}. {_single_line(article.title)}",
                    f"   Publisher: {_single_line(article.publisher or 'Unavailable')}",
                    f"   Published: {article.published_at.isoformat()}",
                    f"   Link: {article.article_url}",
                ]
            )
            if article.description:
                lines.extend(
                    [
                        f"   RSS description: {_single_line(article.description)}",
                        "   Description source: Google News RSS",
                    ]
                )
            if index < len(result.articles):
                lines.append("")
        response_text = "\n".join(
            [
                f"Recent articles from {result.provider} (metadata only):",
                "",
                *lines,
                "",
                METADATA_ONLY_NOTICE,
            ]
        )
        return self.make_result(
            task_id=task.task_id,
            execution_status="partial_success" if publisher_missing else "success",
            response=response_text,
            started_at=started_at,
            structured_data={
                "provider": result.provider,
                "feed_url": result.feed_url,
                "retrieved_at": result.retrieved_at.isoformat(),
                "query": result.query,
                "category": result.category,
                "articles": articles_data,
                "content_is_untrusted": True,
            },
            source_attribution=[result.provider],
            warnings=warnings,
            tools_invoked=tools_invoked,
        )

    def _service_error(
        self,
        task_id: str,
        started_at: float,
        tools_invoked: list[str],
        code: str,
        message: str,
    ) -> AgentResult:
        """Return a safe error result without exposing exception internals."""
        return self.make_result(
            task_id=task_id,
            execution_status="error",
            response=message,
            started_at=started_at,
            warnings=[PROVIDER_LIMITATION_WARNING],
            error_details=AgentErrorDetails(code=code, message=message),
            tools_invoked=tools_invoked,
        )


def _validate_task(task: AgentTask | Mapping[str, Any]) -> NewsTask:
    """Validate a typed task or an orchestrator-provided mapping."""
    if isinstance(task, NewsTask):
        return task
    values = task.model_dump() if isinstance(task, AgentTask) else task
    if not isinstance(values, Mapping):
        raise TypeError("Agent task must be a mapping or Pydantic task model.")
    return NewsTask.model_validate(values)


def _task_id(task: AgentTask | Mapping[str, Any]) -> str:
    """Retain a valid supplied task id even when other parameters are invalid."""
    if isinstance(task, AgentTask):
        return task.task_id
    value = task.get("task_id") if isinstance(task, Mapping) else None
    return value if isinstance(value, str) and value else "invalid-news-task"


def _tool_names(tools: list[Any]) -> set[str]:
    """Extract names from dynamically discovered MCP SDK tool objects."""
    return {
        name
        for tool in tools
        if isinstance((name := getattr(tool, "name", None)), str)
    }


def _tool_was_invoked(client: Any) -> bool:
    """Count actual provider operation attempts, preserving compatibility with fakes."""
    invoked = getattr(client, "last_call_was_invoked", None)
    if isinstance(invoked, bool):
        return invoked
    return not bool(getattr(client, "last_call_was_cached", False))


def _single_line(value: str) -> str:
    """Prevent untrusted RSS text from controlling the response layout."""
    return re.sub(r"\s+", " ", value).strip()


def format_news_result(
    result: AgentResult,
    articles: list[dict[str, Any]],
    *,
    status: AgentStatus,
    notice: str | None = None,
    deduplication: dict[str, Any] | None = None,
) -> AgentResult:
    """Rebuild the visible response from selected RSS metadata without summaries."""
    data = dict(result.structured_data)
    data["articles"] = articles
    if deduplication is not None:
        data["deduplication"] = deduplication
    provider = data.get("provider")
    provider_name = provider if isinstance(provider, str) else "the news provider"

    if articles:
        lines: list[str] = []
        for index, article in enumerate(articles, start=1):
            title = article.get("title")
            published = article.get("published_at")
            article_url = article.get("article_url")
            publisher = article.get("publisher")
            lines.extend(
                [
                    f"{index}. {_single_line(str(title or 'Untitled article'))}",
                    f"   Publisher: {_single_line(str(publisher or 'Unavailable'))}",
                    f"   Published: {_single_line(str(published or 'Unavailable'))}",
                    f"   Link: {_single_line(str(article_url or 'Unavailable'))}",
                ]
            )
            description = article.get("description")
            if isinstance(description, str) and description.strip():
                lines.extend(
                    [
                        f"   RSS description: {_single_line(description)}",
                        "   Description source: Google News RSS",
                    ]
                )
            if index < len(articles):
                lines.append("")
        response = "\n".join(
            [
                f"Recent articles from {provider_name} (metadata only):",
                "",
                *lines,
                "",
                METADATA_ONLY_NOTICE,
            ]
        )
    else:
        response = f"No recent articles were returned from {provider_name}."

    if notice:
        response = f"{notice}\n\n{response}"
    return AgentResult(
        agent_name=result.agent_name,
        task_id=result.task_id,
        execution_status=status,
        response=response,
        structured_data=data,
        source_attribution=list(result.source_attribution),
        warnings=list(result.warnings),
        error_details=result.error_details,
        tools_invoked=list(result.tools_invoked),
        execution_duration_seconds=result.execution_duration_seconds,
    )
