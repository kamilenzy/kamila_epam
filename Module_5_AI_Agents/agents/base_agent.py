"""Shared contracts for deterministic specialized agents."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from time import perf_counter
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

AgentStatus = Literal[
    "success",
    "partial_success",
    "clarification_required",
    "no_results",
    "error",
]


class AgentTask(BaseModel):
    """Common identifier shared by tasks sent to specialized agents."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(default_factory=lambda: uuid4().hex, min_length=1, max_length=128)


class AgentErrorDetails(BaseModel):
    """Safe, structured information about an agent execution failure."""

    code: str
    message: str


class AgentResult(BaseModel):
    """Stable result contract for specialized agents and future orchestration."""

    model_config = ConfigDict(extra="forbid")

    agent_name: str
    task_id: str
    execution_status: AgentStatus
    response: str
    structured_data: dict[str, Any] = Field(default_factory=dict)
    source_attribution: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error_details: AgentErrorDetails | None = None
    tools_invoked: list[str] = Field(default_factory=list)
    execution_duration_seconds: float = Field(ge=0)


class BaseAgent(ABC):
    """Abstract deterministic agent interface with a reusable result factory."""

    def __init__(
        self,
        *,
        name: str,
        role: str,
        description: str,
        capabilities: tuple[str, ...],
    ) -> None:
        """Set the stable metadata consumed by future orchestration components."""
        self.name = name
        self.role = role
        self.description = description
        self.capabilities = capabilities

    @abstractmethod
    async def execute(
        self, task: AgentTask | Mapping[str, Any]
    ) -> AgentResult:
        """Execute a structured task and return a typed result."""

    def make_result(
        self,
        *,
        task_id: str,
        execution_status: AgentStatus,
        response: str,
        started_at: float,
        structured_data: dict[str, Any] | None = None,
        source_attribution: list[str] | None = None,
        warnings: list[str] | None = None,
        error_details: AgentErrorDetails | None = None,
        tools_invoked: list[str] | None = None,
    ) -> AgentResult:
        """Create a result with consistent agent identity and elapsed time."""
        return AgentResult(
            agent_name=self.name,
            task_id=task_id,
            execution_status=execution_status,
            response=response,
            structured_data=structured_data or {},
            source_attribution=source_attribution or [],
            warnings=warnings or [],
            error_details=error_details,
            tools_invoked=tools_invoked or [],
            execution_duration_seconds=max(0.0, perf_counter() - started_at),
        )
