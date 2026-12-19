"""Asynchronous orchestration integrated with the typed PPALE lifecycle."""

import asyncio
import logging
from time import monotonic, perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agents.base_agent import AgentErrorDetails, AgentResult, BaseAgent
from agents.news_agent import NewsAgent
from agents.weather_agent import WeatherAgent
from core.execution_trace import ExecutionTrace, bind_task_trace
from core.intent_parser import IntentParser
from core.memory import ConversationMemory
from core.planner import ExecutionPlan, PlannedTask, Planner
from core.ppale import (
    ClarificationInfo,
    PPALEEvaluation,
    PPALELifecycle,
    PPALEStatus,
)
from utils.cache import InMemoryToolCache
from utils.resilience import remaining_request_seconds, request_deadline_scope

SupervisorStatus = PPALEStatus
logger = logging.getLogger(__name__)


class SupervisorResult(BaseModel):
    """Complete lifecycle output for one conversational request."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    conversation_id: str
    detected_intent: str
    status: SupervisorStatus
    response: str
    execution_plan: ExecutionPlan
    evaluation: PPALEEvaluation
    agent_results: list[AgentResult] = Field(default_factory=list)
    clarification: ClarificationInfo | None = None
    tools_invoked: list[str] = Field(default_factory=list)
    source_attribution: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    execution_trace: ExecutionTrace
    execution_duration_seconds: float = Field(ge=0)


class Supervisor:
    """Reuse parser, planner, agents, and memory through the PPALE lifecycle."""

    def __init__(
        self,
        *,
        weather_agent: BaseAgent | None = None,
        news_agent: BaseAgent | None = None,
        planner: Planner | None = None,
        intent_parser: IntentParser | None = None,
        memory: ConversationMemory | None = None,
        ppale_lifecycle: PPALELifecycle | None = None,
        task_timeout_seconds: float = 30.0,
        request_timeout_seconds: float = 60.0,
        tool_cache: InMemoryToolCache | None = None,
    ) -> None:
        """Configure injected components and an isolated default conversation."""
        if task_timeout_seconds <= 0:
            raise ValueError("task_timeout_seconds must be greater than zero.")
        if request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be greater than zero.")
        self.tool_cache = tool_cache or InMemoryToolCache()
        self.weather_agent = (
            weather_agent
            if weather_agent is not None
            else WeatherAgent(cache=self.tool_cache)
        )
        self.news_agent = (
            news_agent if news_agent is not None else NewsAgent(cache=self.tool_cache)
        )
        self.planner = planner if planner is not None else Planner()
        self.intent_parser = (
            intent_parser if intent_parser is not None else IntentParser()
        )
        self.memory = memory if memory is not None else ConversationMemory()
        self.ppale_lifecycle = (
            ppale_lifecycle if ppale_lifecycle is not None else PPALELifecycle()
        )
        self.task_timeout_seconds = task_timeout_seconds
        self.request_timeout_seconds = request_timeout_seconds

    async def execute(
        self,
        query: str,
        *,
        memory: ConversationMemory | None = None,
        strategy: Literal["parallel", "sequential"] | None = None,
    ) -> SupervisorResult:
        """Run all five PPALE stages for one request and preserve partial results."""
        active_memory = memory if memory is not None else self.memory
        deadline = monotonic() + self.request_timeout_seconds
        with request_deadline_scope(deadline):
            execution = await self.ppale_lifecycle.run(
                query,
                memory=active_memory,
                intent_parser=self.intent_parser,
                planner=self.planner,
                act_runner=self._execute_plan,
                strategy=strategy,
            )
        results = execution.agent_results
        return SupervisorResult(
            request_id=execution.execution_trace.request_id,
            conversation_id=active_memory.conversation_id,
            detected_intent=execution.parsed_intent.intent,
            status=execution.evaluation.status,
            response=execution.response,
            execution_plan=execution.execution_plan,
            evaluation=execution.evaluation,
            agent_results=results,
            clarification=execution.clarification,
            tools_invoked=list(
                dict.fromkeys(
                    tool for result in results for tool in result.tools_invoked
                )
            ),
            source_attribution=list(
                dict.fromkeys(
                    source
                    for result in results
                    for source in result.source_attribution
                )
            ),
            warnings=list(
                dict.fromkeys(
                    warning for result in results for warning in result.warnings
                )
            ),
            execution_trace=execution.execution_trace,
            execution_duration_seconds=execution.execution_duration_seconds,
        )

    async def _execute_plan(
        self, plan: ExecutionPlan, trace: ExecutionTrace
    ) -> list[AgentResult]:
        """Execute all planned tasks with independent timeouts and safe failures."""
        if not plan.tasks:
            return []

        if plan.strategy == "sequential":
            results: list[AgentResult] = []
            for planned in plan.tasks:
                results.append(await self._run_task(planned, plan, trace))
        else:
            # gather preserves the plan order despite different completion times.
            results = list(
                await asyncio.gather(
                    *(self._run_task(planned, plan, trace) for planned in plan.tasks)
                )
            )

        for planned, result in zip(plan.tasks, results):
            trace.add_event(
                stage="Act",
                event_type="task",
                plan_id=plan.plan_id,
                task_id=planned.task.task_id,
                agent_name=result.agent_name,
                duration_seconds=result.execution_duration_seconds,
                outcome=result.execution_status,
                task_ids=[planned.task.task_id],
                message=(
                    f"{planned.domain} task returned {result.execution_status}."
                ),
                details={
                    "domain": planned.domain,
                    "tools_invoked": list(result.tools_invoked),
                },
            )
        return results

    async def _run_task(
        self,
        planned: PlannedTask,
        plan: ExecutionPlan,
        trace: ExecutionTrace,
    ) -> AgentResult:
        """Run one agent task; its timeout or exception cannot cancel its peers."""
        agent = (
            self.weather_agent if planned.domain == "weather" else self.news_agent
        )
        started = perf_counter()
        task_id = planned.task.task_id
        try:
            remaining = remaining_request_seconds()
            timeout = min(
                self.task_timeout_seconds,
                remaining if remaining is not None else self.task_timeout_seconds,
            )
            if timeout <= 0:
                raise asyncio.TimeoutError
            with bind_task_trace(
                trace,
                plan_id=plan.plan_id,
                task_id=task_id,
                agent_name=agent.name,
            ):
                with request_deadline_scope(monotonic() + timeout):
                    result = await asyncio.wait_for(
                        agent.execute(planned.task),
                        timeout=timeout,
                    )
            if not isinstance(result, AgentResult):
                raise TypeError("Agent returned a result outside its contract.")
            if result.task_id != task_id:
                return AgentResult(
                    agent_name=agent.name,
                    task_id=task_id,
                    execution_status="error",
                    response=(
                        "The agent returned a result that could not be matched "
                        "to its task."
                    ),
                    error_details=AgentErrorDetails(
                        code="task_id_mismatch",
                        message=(
                            "Agent result task identifier did not match the "
                            "planned task."
                        ),
                    ),
                    tools_invoked=list(result.tools_invoked),
                    execution_duration_seconds=max(0.0, perf_counter() - started),
                )
            return result
        except asyncio.TimeoutError:
            invoked_tools = list(
                dict.fromkeys(
                    event.mcp_tool_name
                    for event in trace.events
                    if event.event_type == "tool"
                    and event.task_id == task_id
                    and event.mcp_tool_name
                )
            )
            return AgentResult(
                agent_name=agent.name,
                task_id=task_id,
                execution_status="error",
                response=f"The {planned.domain} task timed out.",
                error_details=AgentErrorDetails(
                    code="timeout",
                    message=f"The {planned.domain} agent exceeded its task timeout.",
                ),
                tools_invoked=invoked_tools,
                execution_duration_seconds=max(0.0, perf_counter() - started),
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.error(
                "Agent execution failed for domain=%s task_id=%s.",
                planned.domain,
                task_id,
            )
            return AgentResult(
                agent_name=agent.name,
                task_id=task_id,
                execution_status="error",
                response=f"The {planned.domain} task could not be completed.",
                error_details=AgentErrorDetails(
                    code="agent_execution_error",
                    message="The agent raised an unexpected execution error.",
                ),
                execution_duration_seconds=max(0.0, perf_counter() - started),
            )
