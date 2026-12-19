"""Typed, bounded lifecycle, task, cache, recovery, and MCP trace records."""

import contextvars
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator, Literal

from pydantic import BaseModel, ConfigDict, Field

PPALEStage = Literal["Perceive", "Plan", "Act", "Learn", "Evaluate"]
TraceOutcome = Literal[
    "completed",
    "skipped",
    "interrupted",
    "failed",
    "success",
    "partial_success",
    "clarification_required",
    "no_results",
    "error",
    "conversational",
    "hit",
    "miss",
    "expired",
    "bypassed",
    "retrying",
    "recovered",
    "accepted",
    "preserved_partial",
    "stopped",
]
TraceEventType = Literal["stage", "task", "tool", "cache", "recovery", "reflection"]
CacheStatus = Literal["hit", "miss", "expired", "bypassed", "not_applicable"]


class ExecutionTraceEvent(BaseModel):
    """One observed event with request, task, tool, recovery, and cache metadata."""

    model_config = ConfigDict(extra="forbid")

    request_id: str | None = None
    plan_id: str | None = None
    conversation_id: str | None = None
    task_id: str | None = None
    task_ids: list[str] = Field(default_factory=list)
    stage: PPALEStage
    event_type: TraceEventType = "stage"
    agent_name: str | None = None
    mcp_tool_name: str | None = None
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    duration_seconds: float = Field(ge=0)
    outcome: TraceOutcome
    attempt_number: int | None = Field(default=None, ge=1)
    cache_status: CacheStatus = "not_applicable"
    cache_age_seconds: float | None = Field(default=None, ge=0)
    original_retrieved_at: datetime | None = None
    cache_expires_at: datetime | None = None
    error_category: str | None = None
    recovery_decision: str | None = None
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ExecutionTrace(BaseModel):
    """Trace container scoped to one request and capped to a fixed event count."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    conversation_id: str
    plan_id: str | None = None
    max_events: int = Field(default=256, ge=1, le=4096)
    events: list[ExecutionTraceEvent] = Field(default_factory=list)

    def add_event(
        self,
        *,
        stage: PPALEStage,
        duration_seconds: float,
        outcome: TraceOutcome,
        message: str,
        task_ids: list[str] | None = None,
        details: dict[str, Any] | None = None,
        event_type: TraceEventType = "stage",
        plan_id: str | None = None,
        task_id: str | None = None,
        agent_name: str | None = None,
        mcp_tool_name: str | None = None,
        attempt_number: int | None = None,
        cache_status: CacheStatus = "not_applicable",
        cache_age_seconds: float | None = None,
        original_retrieved_at: datetime | None = None,
        cache_expires_at: datetime | None = None,
        error_category: str | None = None,
        recovery_decision: str | None = None,
    ) -> ExecutionTraceEvent:
        """Append a validated observation, retaining only the newest bounded events."""
        event = ExecutionTraceEvent(
            request_id=self.request_id,
            conversation_id=self.conversation_id,
            plan_id=plan_id or self.plan_id,
            task_id=task_id,
            task_ids=task_ids or [],
            stage=stage,
            event_type=event_type,
            agent_name=agent_name,
            mcp_tool_name=mcp_tool_name,
            duration_seconds=duration_seconds,
            outcome=outcome,
            attempt_number=attempt_number,
            cache_status=cache_status,
            cache_age_seconds=cache_age_seconds,
            original_retrieved_at=original_retrieved_at,
            cache_expires_at=cache_expires_at,
            error_category=error_category,
            recovery_decision=recovery_decision,
            message=message,
            details=details or {},
        )
        self.events.append(event)
        if len(self.events) > self.max_events:
            del self.events[: len(self.events) - self.max_events]
        return event


class _TaskTraceContext(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    trace: ExecutionTrace
    plan_id: str
    task_id: str
    agent_name: str


_ACTIVE_TASK_TRACE: contextvars.ContextVar[_TaskTraceContext | None] = (
    contextvars.ContextVar("active_task_trace", default=None)
)


@contextmanager
def bind_task_trace(
    trace: ExecutionTrace,
    *,
    plan_id: str,
    task_id: str,
    agent_name: str,
) -> Iterator[None]:
    """Bind MCP events from one concurrent agent task to its request trace."""
    token = _ACTIVE_TASK_TRACE.set(
        _TaskTraceContext(
            trace=trace,
            plan_id=plan_id,
            task_id=task_id,
            agent_name=agent_name,
        )
    )
    try:
        yield
    finally:
        _ACTIVE_TASK_TRACE.reset(token)


def record_active_tool_event(
    *,
    event_type: Literal["tool", "cache", "recovery"],
    tool_name: str | None,
    outcome: TraceOutcome,
    duration_seconds: float,
    message: str,
    attempt_number: int | None = None,
    cache_status: CacheStatus = "not_applicable",
    cache_age_seconds: float | None = None,
    original_retrieved_at: datetime | None = None,
    cache_expires_at: datetime | None = None,
    error_category: str | None = None,
    recovery_decision: str | None = None,
    details: dict[str, Any] | None = None,
) -> ExecutionTraceEvent | None:
    """Record an actual nested MCP/cache event when a task trace is active."""
    context = _ACTIVE_TASK_TRACE.get()
    if context is None:
        return None
    return context.trace.add_event(
        stage="Act",
        event_type=event_type,
        plan_id=context.plan_id,
        task_id=context.task_id,
        agent_name=context.agent_name,
        mcp_tool_name=tool_name,
        outcome=outcome,
        duration_seconds=duration_seconds,
        message=message,
        attempt_number=attempt_number,
        cache_status=cache_status,
        cache_age_seconds=cache_age_seconds,
        original_retrieved_at=original_retrieved_at,
        cache_expires_at=cache_expires_at,
        error_category=error_category,
        recovery_decision=recovery_decision,
        details=details,
    )
