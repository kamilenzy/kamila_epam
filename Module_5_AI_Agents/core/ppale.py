"""Typed deterministic Perceive, Plan, Act, Learn, Evaluate lifecycle."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from time import perf_counter
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agents.base_agent import AgentErrorDetails, AgentResult, AgentStatus
from agents.news_agent import NewsTask, format_news_result
from core.execution_trace import ExecutionTrace, TraceOutcome
from core.intent_parser import IntentParser, ParsedIntent
from core.memory import (
    ConversationMemory,
    LocationCandidate,
    normalize_article_identifier,
)
from core.planner import ExecutionPlan, Planner
from core.reflection import ReflectionAssessment, ReflectionEngine

PPALEStatus = Literal[
    "success",
    "partial_success",
    "clarification_required",
    "no_results",
    "error",
    "conversational",
]
ActRunner = Callable[
    [ExecutionPlan, ExecutionTrace], Awaitable[list[AgentResult]]
]


class ClarificationInfo(BaseModel):
    """Structured clarification prompt and validated location candidates."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    required_parameters: list[str] = Field(default_factory=list)
    candidates: list[LocationCandidate] = Field(default_factory=list)


class PPALETaskError(BaseModel):
    """Safe error metadata collected during evaluation."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    code: str
    message: str


class PPALEEvaluation(BaseModel):
    """Measured request completeness and aggregate lifecycle outcome."""

    model_config = ConfigDict(extra="forbid")

    status: PPALEStatus
    completed_task_ids: list[str] = Field(default_factory=list)
    incomplete_task_ids: list[str] = Field(default_factory=list)
    requested_article_count: int | None = None
    retrieved_candidate_count: int = 0
    excluded_duplicate_count: int = 0
    returned_article_count: int = 0
    article_count_satisfied: bool | None = None
    missing_attribution_task_ids: list[str] = Field(default_factory=list)
    structured_errors: list[PPALETaskError] = Field(default_factory=list)
    reflection_assessments: list[ReflectionAssessment] = Field(default_factory=list)
    system_failure: bool = False
    outcome_summary: str


class PPALEExecution(BaseModel):
    """All typed outputs from one completed or intentionally skipped lifecycle."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    parsed_intent: ParsedIntent
    execution_plan: ExecutionPlan
    agent_results: list[AgentResult] = Field(default_factory=list)
    clarification: ClarificationInfo | None = None
    response: str
    evaluation: PPALEEvaluation
    execution_trace: ExecutionTrace
    execution_duration_seconds: float = Field(ge=0)


class PPALELifecycle:
    """Compose existing parser, planner, Supervisor act runner, and memory."""

    async def run(
        self,
        query: str,
        *,
        memory: ConversationMemory,
        intent_parser: IntentParser,
        planner: Planner,
        act_runner: ActRunner,
        strategy: Literal["parallel", "sequential"] | None = None,
    ) -> PPALEExecution:
        """Run the five named stages without duplicating existing components."""
        started = perf_counter()
        request_id = uuid4().hex
        trace = ExecutionTrace(
            request_id=request_id,
            conversation_id=memory.conversation_id,
        )

        parsed = self.perceive(query, memory, intent_parser, trace)
        plan = self.plan(
            parsed,
            planner,
            memory.conversation_id,
            trace,
            strategy=strategy,
        )
        agent_results = await self.act(plan, act_runner, trace)
        agent_results = self.learn(
            query, parsed, plan, agent_results, memory, trace
        )
        clarification = _clarification_info(plan, agent_results, memory)
        evaluation = self.evaluate(
            plan, agent_results, clarification, trace
        )
        response = _aggregate_response(
            plan, agent_results, clarification, evaluation.status
        )
        return PPALEExecution(
            parsed_intent=parsed,
            execution_plan=plan,
            agent_results=agent_results,
            clarification=clarification,
            response=response,
            evaluation=evaluation,
            execution_trace=trace,
            execution_duration_seconds=max(0.0, perf_counter() - started),
        )

    @staticmethod
    def perceive(
        query: str,
        memory: ConversationMemory,
        intent_parser: IntentParser,
        trace: ExecutionTrace,
    ) -> ParsedIntent:
        """Parse explicit intent and conversational context with measured trace."""
        started = perf_counter()
        before = memory.snapshot()
        parsed = intent_parser.parse(query, memory)
        after = memory.snapshot()
        memory_updates: list[str] = []
        if before.weather_context != after.weather_context:
            memory_updates.append("confirmed_weather_location")
        if (
            before.pending_location_clarification
            != after.pending_location_clarification
        ):
            memory_updates.append("pending_location_clarification")
        outcome: TraceOutcome = (
            "clarification_required"
            if parsed.clarification_required
            else "completed"
        )
        trace.add_event(
            stage="Perceive",
            duration_seconds=max(0.0, perf_counter() - started),
            outcome=outcome,
            message=f"Detected {parsed.intent} intent using explicit rules.",
            details={
                "explicit_parameter_names": sorted(
                    parsed.explicitly_supplied_parameters
                ),
                "inherited_parameter_names": sorted(parsed.inherited_parameters),
                "missing_required_parameters": list(
                    parsed.missing_required_parameters
                ),
                "matched_rules": list(parsed.matched_rules),
                "memory_updates": memory_updates,
            },
        )
        return parsed

    @staticmethod
    def plan(
        parsed: ParsedIntent,
        planner: Planner,
        conversation_id: str,
        trace: ExecutionTrace,
        *,
        strategy: Literal["parallel", "sequential"] | None = None,
    ) -> ExecutionPlan:
        """Delegate task construction and record the selected execution strategy."""
        started = perf_counter()
        plan = planner.plan(
            parsed,
            conversation_id=conversation_id,
            strategy=strategy,
        )
        trace.plan_id = plan.plan_id
        trace.add_event(
            stage="Plan",
            duration_seconds=max(0.0, perf_counter() - started),
            outcome="completed",
            task_ids=[planned.task.task_id for planned in plan.tasks],
            plan_id=plan.plan_id,
            message=(
                f"Planned {len(plan.tasks)} task(s) using {plan.strategy} strategy."
            ),
            details={
                "decisions": list(plan.decisions),
                "domains": [planned.domain for planned in plan.tasks],
                "news_continuation": plan.news_continuation,
                "requested_article_count": plan.requested_article_count,
            },
        )
        return plan

    @staticmethod
    async def act(
        plan: ExecutionPlan,
        act_runner: ActRunner,
        trace: ExecutionTrace,
    ) -> list[AgentResult]:
        """Reuse Supervisor task execution, timeouts, and peer-failure isolation."""
        started = perf_counter()
        task_ids = [planned.task.task_id for planned in plan.tasks]
        if not plan.tasks:
            trace.add_event(
                stage="Act",
                duration_seconds=0,
                outcome="skipped",
                message="No agent tasks were planned.",
                details={"reason": "no_executable_agent_work"},
            )
            return []
        try:
            results = await act_runner(plan, trace)
        except asyncio.CancelledError:
            trace.add_event(
                stage="Act",
                duration_seconds=max(0.0, perf_counter() - started),
                outcome="interrupted",
                task_ids=task_ids,
                message="Agent execution was cancelled before completion.",
            )
            raise
        except Exception:
            results = [
                AgentResult(
                    agent_name=f"{planned.domain.title()} Agent",
                    task_id=planned.task.task_id,
                    execution_status="error",
                    response=f"The {planned.domain} task could not be completed.",
                    error_details=AgentErrorDetails(
                        code="act_stage_error",
                        message="Supervisor execution did not return a task result.",
                    ),
                    execution_duration_seconds=max(
                        0.0, perf_counter() - started
                    ),
                )
                for planned in plan.tasks
            ]
            trace.add_event(
                stage="Act",
                duration_seconds=max(0.0, perf_counter() - started),
                outcome="failed",
                task_ids=task_ids,
                message="The Act stage failed; task errors were recorded.",
            )
            return results

        trace.add_event(
            stage="Act",
            duration_seconds=max(0.0, perf_counter() - started),
            outcome="completed",
            task_ids=task_ids,
            message="Planned agent work completed or returned structured outcomes.",
            details={
                "task_statuses": {
                    result.task_id: result.execution_status for result in results
                },
                "tools_invoked": list(
                    dict.fromkeys(
                        tool for result in results for tool in result.tools_invoked
                    )
                ),
            },
        )
        return results

    @staticmethod
    def learn(
        query: str,
        parsed: ParsedIntent,
        plan: ExecutionPlan,
        results: list[AgentResult],
        memory: ConversationMemory,
        trace: ExecutionTrace,
    ) -> list[AgentResult]:
        """Validate results, deduplicate continuation news, then update session state."""
        started = perf_counter()
        memory.record_turn(query, parsed)
        task_by_id = {planned.task.task_id: planned for planned in plan.tasks}
        final_results: list[AgentResult] = []
        memory_updates = ["conversation_turn"]
        displayed_count = 0
        recorded_identifier_count = 0
        news_metrics: list[dict[str, Any]] = []

        for result in results:
            planned = task_by_id.get(result.task_id)
            final_result = result
            if (
                planned is not None
                and planned.domain == "news"
                and isinstance(planned.task, NewsTask)
                and result.execution_status
                in {"success", "partial_success", "no_results"}
            ):
                final_result, metrics = _finalize_news_result(
                    result,
                    planned.task,
                    plan,
                    memory,
                )
                news_metrics.append(metrics)
                displayed_articles = final_result.structured_data.get("articles", [])
                if isinstance(displayed_articles, list):
                    displayed_count += len(displayed_articles)

            before = memory.snapshot()
            memory.update_from_result(parsed, final_result)
            after = memory.snapshot()
            if before.last_task != after.last_task:
                memory_updates.append(f"last_task:{final_result.task_id}")
            if before.weather_context != after.weather_context:
                memory_updates.append("confirmed_weather_location")
            if before.news_context != after.news_context:
                memory_updates.append("news_request_context")
            if (
                before.pending_location_clarification
                != after.pending_location_clarification
            ):
                memory_updates.append("pending_location_clarification")

            if (
                planned is not None
                and planned.domain == "news"
                and isinstance(planned.task, NewsTask)
                and final_result.execution_status in {"success", "partial_success"}
            ):
                articles = final_result.structured_data.get("articles", [])
                identifiers = [
                    article["article_url"]
                    for article in articles
                    if isinstance(article, Mapping)
                    and isinstance(article.get("article_url"), str)
                ] if isinstance(articles, list) else []
                added = memory.record_displayed_articles(
                    topic=planned.task.topic,
                    category=planned.task.category,
                    language=planned.task.language,
                    country=planned.task.country,
                    identifiers=identifiers,
                )
                recorded_identifier_count += added
                if added:
                    memory_updates.append(
                        f"displayed_news_article_ids:{added}"
                    )
            final_results.append(final_result)

        if plan.news_continuation and any(
            planned.domain == "news" for planned in plan.tasks
        ):
            parsed.duplicate_exclusion_implemented = True
        trace.add_event(
            stage="Learn",
            duration_seconds=max(0.0, perf_counter() - started),
            outcome="completed",
            task_ids=[result.task_id for result in final_results],
            message=(
                "Recorded one turn, validated result updates, and stored only "
                "article identifiers included in the response."
            ),
            details={
                "memory_updates": list(dict.fromkeys(memory_updates)),
                "displayed_article_count": displayed_count,
                "new_article_identifiers_recorded": recorded_identifier_count,
                "news_deduplication": news_metrics,
            },
        )
        return final_results

    @staticmethod
    def evaluate(
        plan: ExecutionPlan,
        results: list[AgentResult],
        clarification: ClarificationInfo | None,
        trace: ExecutionTrace,
    ) -> PPALEEvaluation:
        """Assess completeness, status, sources, article counts, and safe errors."""
        started = perf_counter()
        planned_by_id = {
            planned.task.task_id: planned for planned in plan.tasks
        }
        successful_statuses = {"success"}
        completed: list[str] = []
        incomplete: list[str] = []
        structured_errors: list[PPALETaskError] = []
        reflection_assessments: list[ReflectionAssessment] = []
        missing_attribution: list[str] = []
        returned_articles = 0
        retrieved_candidates = 0
        excluded_duplicates = 0
        requested = plan.requested_article_count

        for result in results:
            planned = planned_by_id.get(result.task_id)
            tool_events = [
                event
                for event in trace.events
                if event.event_type in {"tool", "recovery"}
                and event.task_id == result.task_id
                and event.attempt_number is not None
            ]
            observed_attempts = max(
                (event.attempt_number or 1 for event in tool_events),
                default=1,
            )
            if any(
                event.recovery_decision == "stop"
                for event in tool_events
            ):
                observed_attempts = max(observed_attempts, 2)
            assessment = ReflectionEngine().assess(
                result,
                domain=planned.domain if planned is not None else "unknown",
                task_type=(
                    getattr(planned.task, "task_type", None)
                    if planned is not None
                    else None
                ),
                requested_count=(
                    requested
                    if planned is not None and planned.domain == "news"
                    else None
                ),
                attempts_observed=observed_attempts,
            )
            reflection_assessments.append(assessment)
            trace.add_event(
                stage="Evaluate",
                event_type="reflection",
                plan_id=plan.plan_id,
                task_id=result.task_id,
                agent_name=result.agent_name,
                duration_seconds=0,
                outcome=assessment.final_outcome,
                error_category=assessment.error_category,
                recovery_decision=assessment.recommended_recovery_action,
                message=assessment.concise_explanation,
                details={
                    "result_complete": assessment.result_complete,
                    "retry_eligible": assessment.retry_eligible,
                    "attempts_observed": assessment.attempts_observed,
                },
            )
            if (
                result.execution_status in successful_statuses
                and assessment.result_complete
            ):
                completed.append(result.task_id)
            else:
                incomplete.append(result.task_id)
                if (
                    result.execution_status == "success"
                    and not assessment.result_complete
                ):
                    structured_errors.append(
                        PPALETaskError(
                            task_id=result.task_id,
                            code="incomplete_result",
                            message=assessment.concise_explanation,
                        )
                    )
            if result.error_details is not None:
                structured_errors.append(
                    PPALETaskError(
                        task_id=result.task_id,
                        code=result.error_details.code,
                        message=result.error_details.message,
                    )
                )
            if (
                planned is not None
                and result.execution_status in {"success", "partial_success"}
                and not result.source_attribution
            ):
                missing_attribution.append(result.task_id)
            if planned is not None and planned.domain == "news":
                articles = result.structured_data.get("articles", [])
                if isinstance(articles, list):
                    returned_articles += len(articles)
                dedupe = result.structured_data.get("deduplication", {})
                if isinstance(dedupe, Mapping):
                    retrieved_candidates += _nonnegative_int(
                        dedupe.get("retrieved_candidate_count")
                    )
                    excluded_duplicates += _nonnegative_int(
                        dedupe.get("total_excluded_duplicate_count")
                    )

        has_news_task = any(task.domain == "news" for task in plan.tasks)
        article_count_satisfied = (
            returned_articles >= requested
            if requested is not None and has_news_task
            else None
        )
        statuses = [result.execution_status for result in results]
        useful = any(
            assessment.final_outcome in {"success", "partial_success"}
            for assessment in reflection_assessments
        )
        has_execution_error = "error" in statuses
        has_incomplete = any(
            status in {"partial_success", "no_results", "clarification_required"}
            for status in statuses
        )
        has_incomplete = has_incomplete or plan.clarification_required
        has_incomplete = has_incomplete or bool(missing_attribution)
        has_incomplete = has_incomplete or any(
            not assessment.result_complete
            and assessment.final_outcome in {"success", "partial_success"}
            for assessment in reflection_assessments
        )

        if not results:
            status: PPALEStatus = (
                "clarification_required"
                if clarification is not None or plan.clarification_required
                else "conversational"
            )
        elif useful and (has_execution_error or has_incomplete):
            status = "partial_success"
        elif useful:
            status = "success"
        elif has_execution_error:
            status = "error"
        elif "clarification_required" in statuses or clarification is not None:
            status = "clarification_required"
        elif statuses and all(item == "no_results" for item in statuses):
            status = "no_results"
        else:
            status = "error"

        if status == "success":
            summary = "All planned tasks returned complete results."
        elif status == "partial_success":
            summary = "Some requested information was incomplete or unavailable."
        elif status == "clarification_required":
            summary = "Execution is waiting for explicit user clarification."
        elif status == "no_results":
            summary = "Executed tasks returned no usable results."
        elif status == "error":
            summary = "No complete result could be returned because execution failed."
        else:
            summary = "No external task was required for this request."

        evaluation = PPALEEvaluation(
            status=status,
            completed_task_ids=completed,
            incomplete_task_ids=incomplete,
            requested_article_count=requested if has_news_task else None,
            retrieved_candidate_count=retrieved_candidates,
            excluded_duplicate_count=excluded_duplicates,
            returned_article_count=returned_articles,
            article_count_satisfied=article_count_satisfied,
            missing_attribution_task_ids=missing_attribution,
            structured_errors=structured_errors,
            reflection_assessments=reflection_assessments,
            system_failure=has_execution_error,
            outcome_summary=summary,
        )
        trace.add_event(
            stage="Evaluate",
            duration_seconds=max(0.0, perf_counter() - started),
            outcome=status,
            task_ids=[planned.task.task_id for planned in plan.tasks],
            message=summary,
            details={
                "completed_task_ids": completed,
                "incomplete_task_ids": incomplete,
                "requested_article_count": evaluation.requested_article_count,
                "retrieved_candidate_count": retrieved_candidates,
                "excluded_duplicate_count": excluded_duplicates,
                "returned_article_count": returned_articles,
                "article_count_satisfied": article_count_satisfied,
                "missing_attribution_task_ids": missing_attribution,
                "system_failure": evaluation.system_failure,
                "reflection_assessments": [
                    item.model_dump(mode="json")
                    for item in reflection_assessments
                ],
                "expected_clarification": status == "clarification_required",
                "factual_verification_performed": False,
            },
        )
        return evaluation


def _finalize_news_result(
    result: AgentResult,
    task: NewsTask,
    plan: ExecutionPlan,
    memory: ConversationMemory,
) -> tuple[AgentResult, dict[str, Any]]:
    """Select unseen articles for continuation and report actual retrieval counts."""
    data = result.structured_data
    raw_articles = data.get("articles", [])
    candidates = raw_articles if isinstance(raw_articles, list) else []
    requested = plan.requested_article_count or task.limit
    retrieved_count = len(candidates)
    continuation = plan.news_continuation
    previously_displayed = (
        memory.displayed_article_identifiers(
            topic=task.topic,
            category=task.category,
            language=task.language,
            country=task.country,
        )
        if continuation
        else set()
    )
    selected: list[dict[str, Any]] = []
    seen_in_batch: set[str] = set()
    previously_excluded = 0
    batch_duplicates_excluded = 0
    invalid_identifiers = 0

    for raw in candidates:
        if not isinstance(raw, Mapping):
            invalid_identifiers += 1
            continue
        article_url = raw.get("article_url")
        if not isinstance(article_url, str):
            invalid_identifiers += 1
            continue
        identifier = normalize_article_identifier(article_url)
        if not identifier:
            invalid_identifiers += 1
            continue
        if identifier in seen_in_batch:
            batch_duplicates_excluded += 1
            continue
        seen_in_batch.add(identifier)
        if identifier in previously_displayed:
            previously_excluded += 1
            continue
        selected.append(dict(raw))

    available_unseen = len(selected)
    selected = selected[:requested]
    if continuation:
        if not selected:
            status: AgentStatus = "no_results"
            notice = (
                f"No unseen articles remain for the requested {requested}; "
                f"retrieved {retrieved_count} candidates and excluded "
                f"{previously_excluded} previously displayed duplicates."
            )
        elif len(selected) < requested:
            status = "partial_success"
            notice = (
                f"Only {len(selected)} unseen article(s) were available for the "
                f"requested {requested}; retrieved {retrieved_count} candidates "
                f"and excluded {previously_excluded} previously displayed duplicates."
            )
        else:
            status = (
                "partial_success"
                if result.execution_status == "partial_success"
                else "success"
            )
            notice = None
    elif not selected:
        status = "no_results"
        notice = None
    elif len(selected) < requested:
        status = "partial_success"
        notice = (
            f"Only {len(selected)} of {requested} requested article(s) were available "
            f"from {retrieved_count} retrieved candidate(s)."
        )
    else:
        status = (
            "partial_success"
            if result.execution_status == "partial_success"
            else "success"
        )
        notice = None

    excluded_total = previously_excluded + batch_duplicates_excluded
    metrics = {
        "continuation": continuation,
        "requested_count": requested,
        "retrieved_candidate_count": retrieved_count,
        "previously_displayed_excluded_count": previously_excluded,
        "in_batch_duplicate_excluded_count": batch_duplicates_excluded,
        "total_excluded_duplicate_count": excluded_total,
        "available_unseen_count": available_unseen,
        "returned_article_count": len(selected),
        "invalid_identifier_count": invalid_identifiers,
    }
    if invalid_identifiers:
        notice = (
            f"{notice}\n" if notice else ""
        ) + (
            f"{invalid_identifiers} candidate(s) without a stable article URL "
            "were not displayed."
        )
        if status == "success":
            status = "partial_success"
    if len(selected) < requested and status == "success":
        status = "partial_success"
    return (
        format_news_result(
            result,
            selected,
            status=status,
            notice=notice,
            deduplication=metrics,
        ),
        metrics,
    )


def _clarification_info(
    plan: ExecutionPlan,
    results: list[AgentResult],
    memory: ConversationMemory,
) -> ClarificationInfo | None:
    """Build clarification only from validated live result or session candidates."""
    candidates: list[LocationCandidate] = []
    for result in results:
        if result.execution_status != "clarification_required":
            continue
        raw_candidates = result.structured_data.get("candidates")
        if not isinstance(raw_candidates, list):
            continue
        for raw in raw_candidates:
            try:
                candidates.append(LocationCandidate.model_validate(raw))
            except (ValidationError, TypeError):
                continue
    pending = memory.state.pending_location_clarification
    if not candidates and pending is not None:
        candidates = [
            item.model_copy(deep=True) for item in pending.candidates
        ]
    if not plan.clarification_required and not candidates:
        return None

    prompt = plan.user_response or "Please provide the missing information."
    if candidates:
        prompt = (
            "Please choose one of these locations by number or by a unique name, "
            "administrative region, or country:"
        )
    return ClarificationInfo(
        prompt=prompt,
        required_parameters=plan.missing_required_parameters,
        candidates=candidates,
    )


def _aggregate_response(
    plan: ExecutionPlan,
    results: list[AgentResult],
    clarification: ClarificationInfo | None,
    status: PPALEStatus,
) -> str:
    """Compose only final selected agent responses and actionable clarification."""
    if not results:
        return plan.user_response or "I could not determine a task to execute."

    sections: list[str] = []
    planned_domains = {
        planned.task.task_id: planned.domain for planned in plan.tasks
    }
    for result in results:
        domain = planned_domains.get(result.task_id, "agent")
        label = "Weather" if domain == "weather" else "News"
        if result.execution_status == "clarification_required":
            continue
        if result.execution_status == "error":
            sections.append(f"{label} could not be completed: {result.response}")
        elif result.execution_status == "no_results":
            sections.append(f"{label}: {result.response}")
        else:
            sections.append(f"{label}:\n{result.response}")

    if clarification is not None:
        lines = [clarification.prompt]
        for index, candidate in enumerate(clarification.candidates, start=1):
            location_parts = [
                candidate.admin1,
                candidate.country,
            ]
            description = ", ".join(item for item in location_parts if item)
            name = candidate.name
            if description:
                name = f"{name}, {description}"
            lines.append(f"{index}. {name}")
        sections.append("\n".join(lines))
    if not sections and plan.user_response:
        sections.append(plan.user_response)
    if not sections:
        sections.append("No usable result was returned.")
    if status == "partial_success":
        sections.append(
            "Some requested information was unavailable; "
            "the available results are shown above."
        )
    return "\n\n".join(sections)


def _nonnegative_int(value: Any) -> int:
    """Read an untrusted metric only when it is a non-negative integer."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return 0
