"""Tests for the shared specialized-agent contracts."""

import pytest
from pydantic import ValidationError

from agents.base_agent import AgentResult, AgentTask, BaseAgent


class ExampleAgent(BaseAgent):
    """Minimal concrete agent used to test the abstract interface."""

    def __init__(self) -> None:
        super().__init__(
            name="Example",
            role="Test role",
            description="Test agent",
            capabilities=("test",),
        )

    async def execute(self, task: AgentTask) -> AgentResult:
        return self.make_result(
            task_id=task.task_id,
            execution_status="success",
            response="done",
            started_at=0,
        )


def test_base_agent_exposes_metadata_and_result_contract() -> None:
    """The common result model accepts all required metadata."""
    agent = ExampleAgent()
    result = AgentResult(
        agent_name=agent.name,
        task_id="task-1",
        execution_status="partial_success",
        response="Some values were unavailable.",
        structured_data={"value": None},
        source_attribution=["Open-Meteo"],
        warnings=["Missing values were not inferred."],
        tools_invoked=["get_weather"],
        execution_duration_seconds=0.01,
    )

    assert agent.capabilities == ("test",)
    assert result.execution_status == "partial_success"
    assert result.structured_data == {"value": None}
    assert result.tools_invoked == ["get_weather"]


def test_agent_task_generates_identifier_and_rejects_unknown_fields() -> None:
    """Task identifiers are available by default and task contracts stay typed."""
    assert AgentTask().task_id
    with pytest.raises(ValidationError):
        AgentTask(unexpected="value")


def test_base_agent_is_abstract() -> None:
    """The shared interface cannot be used without a concrete execute method."""
    with pytest.raises(TypeError):
        BaseAgent(
            name="base",
            role="base",
            description="base",
            capabilities=(),
        )
