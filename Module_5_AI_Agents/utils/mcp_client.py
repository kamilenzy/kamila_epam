"""Reusable stdio client for configured local MCP servers."""

import asyncio
import json
import math
import re
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool

from core.execution_trace import record_active_tool_event
from core.reflection import TRANSIENT_ERROR_CATEGORIES, classify_error
from utils.cache import CacheLookup, InMemoryToolCache, tool_cache_ttl
from utils.resilience import remaining_request_seconds

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "mcp_config" / "servers.json"


class MCPClientError(RuntimeError):
    """Base error for MCP client configuration and protocol failures."""


class MCPClientConfigurationError(MCPClientError):
    """Raised when a configured MCP server cannot be resolved."""


class MCPClientConnectionError(MCPClientError):
    """Raised when a local MCP server process cannot be connected."""


class MCPClientTimeoutError(MCPClientError):
    """Raised when an MCP operation exceeds its timeout."""


class MCPToolCallError(MCPClientError):
    """Raised when an MCP tool reports an error."""

    def __init__(self, message: str, *, error_code: str = "tool_error") -> None:
        super().__init__(message)
        self.error_code = error_code


class MCPClient:
    """Manage a subprocess-backed MCP session for any configured server."""

    def __init__(
        self,
        server_name: str,
        config_path: str | Path | None = None,
        timeout_seconds: float = 30.0,
        cache: InMemoryToolCache | None = None,
        max_retries: int = 1,
        retry_backoff_seconds: float = 0.1,
    ) -> None:
        """Load a configured server and prepare a bounded MCP session."""
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero.")
        if max_retries < 0 or max_retries > 1:
            raise ValueError("max_retries must be between zero and one.")
        if retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds cannot be negative.")
        self.server_name = server_name
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.cache = cache or InMemoryToolCache()
        self._last_call_was_cached = False
        self._last_call_was_invoked = False
        self._session: ClientSession | None = None
        self._server_parameters = self._load_server_parameters(
            server_name,
            Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH,
        )

    @staticmethod
    def _load_server_parameters(
        server_name: str, config_path: Path
    ) -> StdioServerParameters:
        """Resolve a portable server entry from the MCP configuration file."""
        if not config_path.is_absolute():
            config_path = PROJECT_ROOT / config_path
        try:
            configuration = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise MCPClientConfigurationError(
                f"Could not read MCP configuration at {config_path}."
            ) from exc

        servers = configuration.get("servers") if isinstance(configuration, dict) else None
        if not isinstance(servers, dict):
            raise MCPClientConfigurationError(
                "MCP configuration must contain a 'servers' object."
            )
        server = servers.get(server_name)
        if not isinstance(server, dict):
            raise MCPClientConfigurationError(
                f"MCP server '{server_name}' is not configured."
            )

        command = server.get("command")
        args = server.get("args", [])
        cwd = server.get("cwd", ".")
        env = server.get("env", {})
        if not isinstance(command, str) or not command:
            raise MCPClientConfigurationError(
                f"MCP server '{server_name}' must define a command."
            )
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise MCPClientConfigurationError(
                f"MCP server '{server_name}' args must be a list of strings."
            )
        if not isinstance(cwd, str):
            raise MCPClientConfigurationError(
                f"MCP server '{server_name}' cwd must be a string."
            )
        if not isinstance(env, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in env.items()
        ):
            raise MCPClientConfigurationError(
                f"MCP server '{server_name}' env must contain string values."
            )

        working_directory = Path(cwd)
        if not working_directory.is_absolute():
            working_directory = PROJECT_ROOT / working_directory
        resolved_command = sys.executable if command == "${PYTHON}" else command
        return StdioServerParameters(
            command=resolved_command,
            args=args,
            cwd=working_directory.resolve(),
            env=env,
        )

    @asynccontextmanager
    async def connect(self) -> AsyncIterator["MCPClient"]:
        """Start and initialize the server with one bounded startup recovery."""
        if self._session is not None:
            raise MCPClientError("This MCPClient already has an active session.")

        for attempt in range(1, self.max_retries + 2):
            body_error: BaseException | None = None
            body_traceback = None
            started = perf_counter()
            try:
                async with stdio_client(
                    self._server_parameters
                ) as (read_stream, write_stream):
                    async with ClientSession(
                        read_stream,
                        write_stream,
                        read_timeout_seconds=self.timeout_seconds,
                    ) as session:
                        timeout = self._effective_timeout()
                        try:
                            await asyncio.wait_for(
                                session.initialize(), timeout=timeout
                            )
                        except TimeoutError as exc:
                            raise MCPClientTimeoutError(
                                f"Timed out initializing MCP server '{self.server_name}'."
                            ) from exc
                        except (
                            MCPError,
                            anyio.EndOfStream,
                            anyio.BrokenResourceError,
                        ) as exc:
                            raise MCPClientConnectionError(
                                f"Could not initialize MCP server '{self.server_name}'."
                            ) from exc

                        self._session = session
                        try:
                            yield self
                        except BaseException as exc:
                            body_error = exc
                            body_traceback = exc.__traceback__
                        finally:
                            self._session = None

                if body_error is not None:
                    raise body_error.with_traceback(body_traceback)
                return
            except asyncio.CancelledError:
                raise
            except MCPClientError as exc:
                if body_error is not None:
                    raise body_error.with_traceback(body_traceback)
                category = (
                    "timeout"
                    if isinstance(exc, MCPClientTimeoutError)
                    else "network_connection_failure"
                )
                delay = self._recovery_delay(attempt, category, None)
                if delay is None:
                    self._record_recovery_stopped(
                        attempt, category, operation="server_initialize"
                    )
                    raise
                await self._schedule_recovery(
                    None,
                    attempt,
                    category,
                    delay,
                    operation="server_initialize",
                )
            except (OSError, ValueError, anyio.EndOfStream, anyio.BrokenResourceError) as exc:
                if body_error is not None:
                    raise body_error.with_traceback(body_traceback)
                category = "network_connection_failure"
                delay = self._recovery_delay(attempt, category, None)
                if delay is None:
                    self._record_recovery_stopped(
                        attempt, category, operation="server_initialize"
                    )
                    raise MCPClientConnectionError(
                        f"Could not connect to MCP server '{self.server_name}'."
                    ) from exc
                await self._schedule_recovery(
                    None,
                    attempt,
                    category,
                    delay,
                    operation="server_initialize",
                )
            finally:
                self._session = None

    def _require_session(self) -> ClientSession:
        """Return the connected session or raise a clear usage error."""
        if self._session is None:
            raise MCPClientError("Connect with 'async with client.connect()' first.")
        return self._session

    async def list_tools(self) -> list[Tool]:
        """Discover the connected server's available MCP tools."""
        session = self._require_session()
        for attempt in range(1, self.max_retries + 2):
            timeout = self._effective_timeout()
            try:
                result = await asyncio.wait_for(
                    session.list_tools(), timeout=timeout
                )
                break
            except TimeoutError as exc:
                category = "timeout"
                delay = self._recovery_delay(attempt, category, None)
                if delay is None:
                    self._record_recovery_stopped(
                        attempt, category, operation="tool_discovery"
                    )
                    raise MCPClientTimeoutError(
                        f"Timed out listing tools from '{self.server_name}'."
                    ) from exc
                await self._schedule_recovery(
                    None,
                    attempt,
                    category,
                    delay,
                    operation="tool_discovery",
                )
            except (
                MCPError,
                OSError,
                anyio.EndOfStream,
                anyio.BrokenResourceError,
            ) as exc:
                category = "network_connection_failure"
                delay = self._recovery_delay(attempt, category, None)
                if delay is None:
                    self._record_recovery_stopped(
                        attempt, category, operation="tool_discovery"
                    )
                    raise MCPClientConnectionError(
                        f"Could not list tools from '{self.server_name}'."
                    ) from exc
                await self._schedule_recovery(
                    None,
                    attempt,
                    category,
                    delay,
                    operation="tool_discovery",
                )

        if not isinstance(result, ListToolsResult) or not all(
            isinstance(tool, Tool) for tool in result.tools
        ):
            raise MCPClientError(
                f"MCP server '{self.server_name}' returned an invalid tool listing."
            )
        return result.tools

    def cached_tool_result(
        self, name: str, arguments: dict[str, Any], *, bypass_cache: bool = False
    ) -> dict[str, Any] | None:
        """Return a validated cached result without opening an MCP session."""
        self._last_call_was_cached = False
        self._last_call_was_invoked = False
        if bypass_cache or tool_cache_ttl(self.server_name, name) is None:
            return None
        key = self.cache.make_key(self.server_name, name, arguments)
        lookup = self.cache.lookup(key, remove_expired=False)
        return self._cached_response(name, lookup) if lookup.hit else None

    def _cached_response(self, name: str, lookup: CacheLookup) -> dict[str, Any]:
        if not isinstance(lookup.value, dict):
            raise MCPClientError("Cached MCP response was not a structured object.")
        self._last_call_was_cached = True
        record_active_tool_event(
            event_type="cache",
            tool_name=name,
            outcome="hit",
            duration_seconds=0,
            message="Returned a validated provider result from the in-memory cache.",
            cache_status="hit",
            cache_age_seconds=lookup.age_seconds,
            original_retrieved_at=lookup.retrieved_at,
            cache_expires_at=lookup.expires_at,
            details={"provider_request_performed": False},
        )
        return lookup.value

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        bypass_cache: bool = False,
    ) -> dict[str, Any]:
        """Call a cached MCP operation with one bounded transient recovery."""
        if not name:
            raise ValueError("Tool name must not be empty.")
        if not isinstance(arguments, dict):
            raise TypeError("Tool arguments must be a dictionary.")

        self._last_call_was_cached = False
        self._last_call_was_invoked = False
        session = self._require_session()
        key = self.cache.make_key(self.server_name, name, arguments)
        ttl = tool_cache_ttl(self.server_name, name)
        lookup = self.cache.lookup(key) if ttl is not None and not bypass_cache else None
        if lookup is not None and lookup.hit:
            return self._cached_response(name, lookup)

        cache_status = "bypassed" if bypass_cache else (
            "expired" if lookup is not None and lookup.expired else "miss"
        )
        record_active_tool_event(
            event_type="cache",
            tool_name=name,
            outcome=cache_status,
            duration_seconds=0,
            message=(
                "Cache bypass requested."
                if bypass_cache
                else "No unexpired validated provider result was available."
            ),
            cache_status=cache_status,
            cache_age_seconds=lookup.age_seconds if lookup else None,
            original_retrieved_at=lookup.retrieved_at if lookup else None,
            cache_expires_at=lookup.expires_at if lookup else None,
            details={"expired_entry": bool(lookup and lookup.expired)},
        )

        for attempt in range(1, self.max_retries + 2):
            started = perf_counter()
            timeout = self._effective_timeout()
            try:
                self._last_call_was_invoked = True
                result = await asyncio.wait_for(
                    session.call_tool(
                        name,
                        arguments=arguments,
                        read_timeout_seconds=timeout,
                    ),
                    timeout=timeout,
                )
            except asyncio.CancelledError:
                record_active_tool_event(
                    event_type="tool",
                    tool_name=name,
                    outcome="interrupted",
                    duration_seconds=max(0.0, perf_counter() - started),
                    message="MCP tool operation was interrupted by its request deadline.",
                    attempt_number=attempt,
                    cache_status=cache_status,
                    error_category="timeout",
                    recovery_decision="stop",
                )
                raise
            except TimeoutError as exc:
                category = "timeout"
                delay = self._recovery_delay(attempt, category, None)
                record_active_tool_event(
                    event_type="tool",
                    tool_name=name,
                    outcome="error",
                    duration_seconds=max(0.0, perf_counter() - started),
                    message="MCP tool call exceeded its bounded timeout.",
                    attempt_number=attempt,
                    cache_status=cache_status,
                    error_category=category,
                    recovery_decision="retry" if delay is not None else "stop",
                )
                if delay is not None:
                    await self._schedule_recovery(name, attempt, category, delay)
                    continue
                raise MCPClientTimeoutError(
                    f"Timed out calling MCP tool '{name}'."
                ) from exc
            except (
                MCPError,
                OSError,
                anyio.EndOfStream,
                anyio.BrokenResourceError,
            ) as exc:
                category = "network_connection_failure"
                delay = self._recovery_delay(attempt, category, None)
                record_active_tool_event(
                    event_type="tool",
                    tool_name=name,
                    outcome="error",
                    duration_seconds=max(0.0, perf_counter() - started),
                    message="MCP transport failed during the tool operation.",
                    attempt_number=attempt,
                    cache_status=cache_status,
                    error_category=category,
                    recovery_decision="retry" if delay is not None else "stop",
                )
                if delay is not None:
                    await self._schedule_recovery(name, attempt, category, delay)
                    continue
                raise MCPClientConnectionError(
                    f"Could not call MCP tool '{name}' on '{self.server_name}'."
                ) from exc

            if not isinstance(result, CallToolResult):
                raise MCPClientError(f"MCP tool '{name}' returned an invalid response.")
            if result.is_error:
                detail = " ".join(
                    item.text
                    for item in result.content
                    if isinstance(item, TextContent)
                )
                category = classify_error(None, detail)
                retry_after = _retry_after_from_text(detail)
                delay = self._recovery_delay(attempt, category, retry_after)
                record_active_tool_event(
                    event_type="tool",
                    tool_name=name,
                    outcome="error",
                    duration_seconds=max(0.0, perf_counter() - started),
                    message="MCP server reported a tool error.",
                    attempt_number=attempt,
                    cache_status=cache_status,
                    error_category=category,
                    recovery_decision="retry" if delay is not None else "stop",
                )
                if delay is not None:
                    await self._schedule_recovery(name, attempt, category, delay)
                    continue
                raise MCPToolCallError(
                    "The MCP tool could not complete the request.",
                    error_code=_category_error_code(category),
                )
            if not isinstance(result.structured_content, dict):
                raise MCPClientError(
                    f"MCP tool '{name}' did not return a structured object."
                )

            payload = result.structured_content
            if payload.get("status") == "error":
                raw_error = payload.get("error")
                error = raw_error if isinstance(raw_error, dict) else {}
                raw_code = error.get("code")
                code = raw_code if isinstance(raw_code, str) else None
                raw_message = error.get("message")
                message = raw_message if isinstance(raw_message, str) else ""
                category = classify_error(code, message)
                raw_retry_after = error.get("retry_after_seconds")
                retry_after = (
                    float(raw_retry_after)
                    if isinstance(raw_retry_after, (int, float))
                    and not isinstance(raw_retry_after, bool)
                    and math.isfinite(raw_retry_after)
                    and raw_retry_after >= 0
                    else None
                )
                delay = self._recovery_delay(attempt, category, retry_after)
                record_active_tool_event(
                    event_type="tool",
                    tool_name=name,
                    outcome="error",
                    duration_seconds=max(0.0, perf_counter() - started),
                    message="Provider returned a structured failure.",
                    attempt_number=attempt,
                    cache_status=cache_status,
                    error_category=category,
                    recovery_decision="retry" if delay is not None else "stop",
                )
                if delay is not None:
                    await self._schedule_recovery(name, attempt, category, delay)
                    continue
                return payload

            record_active_tool_event(
                event_type="tool",
                tool_name=name,
                outcome="success",
                duration_seconds=max(0.0, perf_counter() - started),
                message="MCP tool returned a structured provider result.",
                attempt_number=attempt,
                cache_status=cache_status,
                details={
                    "provider_retrieved_at": _retrieved_at(payload),
                    "provider_request_performed": True,
                },
            )
            return payload

        raise MCPClientError("MCP tool recovery ended without a final result.")

    @property
    def last_call_was_cached(self) -> bool:
        """Whether the last tool result came from cache rather than an MCP call."""
        return self._last_call_was_cached

    @property
    def last_call_was_invoked(self) -> bool:
        """Whether the last operation reached an actual MCP tool-call attempt."""
        return self._last_call_was_invoked

    def cache_validated_result(
        self,
        name: str,
        arguments: dict[str, Any],
        value: dict[str, Any],
    ) -> datetime | None:
        """Cache a result only after its owning agent has validated completeness."""
        ttl = tool_cache_ttl(self.server_name, name)
        if ttl is None:
            return None
        key = self.cache.make_key(self.server_name, name, arguments)
        expires_at = self.cache.store(
            key,
            value,
            ttl_seconds=ttl,
            retrieved_at=_retrieved_at(value),
        )
        record_active_tool_event(
            event_type="cache",
            tool_name=name,
            outcome="completed",
            duration_seconds=0,
            message="Validated provider result stored with a bounded TTL.",
            cache_status="miss",
            original_retrieved_at=_parse_retrieved_at(value),
            cache_expires_at=expires_at,
            details={"ttl_seconds": ttl},
        )
        return expires_at

    def _recovery_delay(
        self,
        attempt: int,
        category: str,
        retry_after_seconds: float | None,
    ) -> float | None:
        """Return a retry delay only when category, attempt, and deadline allow it."""
        if (
            category not in TRANSIENT_ERROR_CATEGORIES
            or attempt > self.max_retries
        ):
            return None
        delay = (
            retry_after_seconds
            if retry_after_seconds is not None
            else self.retry_backoff_seconds * attempt
        )
        remaining = remaining_request_seconds()
        retry_budget = min(
            self.timeout_seconds,
            remaining if remaining is not None else self.timeout_seconds,
        )
        if delay >= retry_budget:
            return None
        return delay

    async def _schedule_recovery(
        self,
        name: str | None,
        attempt: int,
        category: str,
        delay: float,
        *,
        operation: str = "mcp_tool_call",
    ) -> None:
        """Trace the approved recovery and wait asynchronously within its budget."""
        record_active_tool_event(
            event_type="recovery",
            tool_name=name,
            outcome="retrying",
            duration_seconds=0,
            message="Retrying only the failed MCP tool operation.",
            attempt_number=attempt + 1,
            error_category=category,
            recovery_decision="retry",
            details={"backoff_seconds": delay, "operation": operation},
        )
        if delay:
            await asyncio.sleep(delay)

    def _record_recovery_stopped(
        self, attempt: int, category: str, *, operation: str
    ) -> None:
        """Record a real transient recovery stop caused by budget or deadline."""
        record_active_tool_event(
            event_type="recovery",
            tool_name=None,
            outcome="stopped",
            duration_seconds=0,
            message="No additional recovery attempt was allowed.",
            attempt_number=attempt,
            error_category=category,
            recovery_decision="stop",
            details={"operation": operation},
        )

    def _effective_timeout(self) -> float:
        remaining = remaining_request_seconds()
        if remaining is None:
            return self.timeout_seconds
        if remaining <= 0:
            raise MCPClientTimeoutError("The overall request deadline expired.")
        return min(self.timeout_seconds, remaining)


def _category_error_code(category: str) -> str:
    return {
        "timeout": "timeout",
        "network_connection_failure": "connection_error",
        "rate_limiting": "rate_limited",
        "temporary_upstream_failure": "temporary_upstream_failure",
        "malformed_provider_response": "malformed_response",
    }.get(category, "tool_error")


def _retrieved_at(payload: dict[str, Any]) -> str | None:
    value = payload.get("retrieved_at")
    return value if isinstance(value, str) else None


def _parse_retrieved_at(payload: dict[str, Any]) -> datetime | None:
    value = _retrieved_at(payload)
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed


def _retry_after_from_text(message: str) -> float | None:
    match = re.search(
        r"\bretry_after_seconds=(\d+(?:\.\d+)?)\b",
        message,
        re.IGNORECASE,
    )
    return float(match.group(1)) if match else None
