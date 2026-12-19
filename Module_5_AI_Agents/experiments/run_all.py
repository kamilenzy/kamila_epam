"""Run reproducible offline experiments and optional limited live trials."""

import argparse
import asyncio
import csv
import json
import platform
import statistics
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from mcp.types import CallToolResult

from agents.base_agent import AgentResult
from agents.news_agent import NewsAgent
from agents.supervisor import Supervisor
from agents.weather_agent import WeatherAgent
from core.intent_parser import IntentParser
from core.memory import ConversationMemory
from core.planner import Planner
from tests.test_news_agent import _article, _news_response
from tests.test_weather_agent import _geocode, _weather
from utils.cache import InMemoryToolCache
from utils.mcp_client import MCPClient

HERE = Path(__file__).parent
RESULTS = HERE / "results"
QUERY = "Weather forecast today and five AI news articles"
LOCATION = {
    "name": "Almaty", "latitude": 43.25, "longitude": 76.95,
    "country_code": "KZ", "country": "Kazakhstan", "admin1": "Almaty",
    "timezone": "Asia/Almaty",
}


def memory_with_context(context: str = "weather") -> ConversationMemory:
    """Seed typed memory using agent-result updates, not private state mutation."""
    memory = ConversationMemory()
    parser = IntentParser()
    if context in {"weather", "both"}:
        memory.update_from_result(
            parser.parse("Weather in Almaty"),
            AgentResult(
                agent_name="Weather Agent", task_id="seed-weather",
                execution_status="success", response="fixture",
                structured_data={"location": LOCATION, "task_type": "current_weather"},
                source_attribution=["Open-Meteo"], execution_duration_seconds=0,
            ),
        )
    if context in {"news", "both"}:
        memory.update_from_result(
            parser.parse("Show me news about AI"),
            AgentResult(
                agent_name="News Agent", task_id="seed-news",
                execution_status="success", response="fixture",
                structured_data={"query": "AI", "category": None, "articles": []},
                source_attribution=["Google News RSS"], execution_duration_seconds=0,
            ),
        )
    return memory


class MockSession:
    """Replace transport/provider calls while retaining real client cache/retry logic."""

    def __init__(self, server, *, delay=0.0, fault=None, article_count=20):
        self.server = server
        self.delay = delay
        self.fault = fault
        self.article_count = article_count
        self.calls = 0

    async def call_tool(self, name, *, arguments, read_timeout_seconds):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fault == "timeout":
            await asyncio.sleep(read_timeout_seconds + 1)
        if self.fault == "unavailable":
            raise OSError("Injected provider unavailability")
        if self.fault == "malformed":
            return CallToolResult(content=[], structured_content={"status": "ok"})
        if self.fault == "permanent" or (
            self.fault in {"transient", "exhaustion"}
            and (self.fault == "exhaustion" or self.calls == 1)
        ):
            code = "invalid_request" if self.fault == "permanent" else "temporary_upstream_failure"
            return CallToolResult(content=[], structured_content={
                "status": "error", "error": {"code": code, "message": code}
            })
        if name == "geocode_location":
            payload = _geocode()
            payload["query"] = arguments["name"]
            payload["candidates"][0]["name"] = arguments["name"]
            if self.fault == "ambiguous":
                payload["status"] = "ambiguous"
                payload["candidates"].append({
                    **payload["candidates"][0], "admin1": "Other region",
                    "latitude": 49.57, "longitude": 72.67,
                })
        elif name == "get_weather":
            payload = _weather()
            payload["latitude"] = arguments["latitude"]
            payload["longitude"] = arguments["longitude"]
            payload["timezone"] = arguments["timezone"]
        else:
            articles = [
                _article(
                    title=f"Fixture article {index}",
                    article_url=f"https://news.google.com/rss/articles/fixture-{index}?oc=5",
                )
                for index in range(min(arguments["limit"], self.article_count))
            ]
            payload = _news_response(articles)
            payload["query"] = arguments.get("topic")
            payload["category"] = arguments.get("category")
        return CallToolResult(content=[], structured_content=payload)


class MockClient(MCPClient):
    """Exercise the real MCP client logic against an in-process mocked session."""

    def __init__(self, server, cache, session):
        super().__init__(server, cache=cache, retry_backoff_seconds=0)
        self.mock_session = session

    @asynccontextmanager
    async def connect(self):
        self._session = self.mock_session
        try:
            yield self
        finally:
            self._session = None

    async def list_tools(self):
        names = (
            ("geocode_location", "get_weather") if self.server_name == "weather"
            else ("get_latest_news", "search_news")
        )
        return [SimpleNamespace(name=name) for name in names]


def mock_supervisor(*, cache=None, delay=0.0, news_fault=None, weather_fault=None,
                    article_count=20, timeout=1.0, memory=None):
    cache = cache or InMemoryToolCache()
    sessions = {
        "weather": MockSession("weather", delay=delay, fault=weather_fault),
        "news": MockSession("news", delay=delay, fault=news_fault, article_count=article_count),
    }

    def factory(server):
        return MockClient(server, cache, sessions[server])

    supervisor = Supervisor(
        weather_agent=WeatherAgent(client_factory=factory, cache=cache),
        news_agent=NewsAgent(client_factory=factory, cache=cache),
        tool_cache=cache, memory=memory, task_timeout_seconds=timeout,
    )
    return supervisor, sessions


def observations(result, wall):
    """Report observed events; mock calls are not real MCP transport requests."""
    events = result.execution_trace.events
    return {
        "wall_seconds": wall,
        "status": result.status,
        "complete": result.status == "success" and not result.evaluation.incomplete_task_ids,
        "mock_or_live_mcp_tool_invocations": sum(e.event_type == "tool" for e in events),
        "agent_seconds": {a.agent_name: a.execution_duration_seconds for a in result.agent_results},
        "cache_events": [
            {"status": e.cache_status, "outcome": e.outcome,
             "age_seconds": e.cache_age_seconds,
             "retrieved_at": e.original_retrieved_at.isoformat() if e.original_retrieved_at else None}
            for e in events if e.event_type == "cache"
        ],
        "retry_attempts": sum(e.event_type == "recovery" and e.outcome == "retrying" for e in events),
    }


async def execute(supervisor, query, **kwargs):
    started = perf_counter()
    result = await supervisor.execute(query, **kwargs)
    return result, observations(result, perf_counter() - started)


async def experiment_a(trials=10, *, live=False):
    rows = []
    for pair in range(trials):
        order = ("parallel", "sequential") if pair % 2 == 0 else ("sequential", "parallel")
        pair_rows = []
        for strategy in order:
            memory = memory_with_context()
            if live:
                supervisor = Supervisor(memory=memory, task_timeout_seconds=45)
            else:
                supervisor, _ = mock_supervisor(delay=0.04, memory=memory)
            result, measured = await execute(supervisor, QUERY, strategy=strategy)
            weather = next(task.task for task in result.execution_plan.tasks if task.domain == "weather")
            if (weather.latitude, weather.longitude) != (LOCATION["latitude"], LOCATION["longitude"]):
                raise AssertionError("Paired trials must use the same confirmed coordinates.")
            row = {"pair": pair + 1, "order": len(pair_rows) + 1, "strategy": strategy, **measured}
            pair_rows.append(row)
            rows.append(row)
        by_strategy = {row["strategy"]: row for row in pair_rows}
        parallel = by_strategy["parallel"]["wall_seconds"]
        sequential = by_strategy["sequential"]["wall_seconds"]
        for row in pair_rows:
            row["paired_speedup"] = sequential / parallel
            row["paired_latency_reduction_percent"] = 100 * (sequential - parallel) / sequential
    return rows


async def experiment_b(*, live=False):
    clock = [0.0]
    cache = InMemoryToolCache(monotonic_clock=lambda: clock[0])
    if live:
        supervisor = Supervisor(tool_cache=cache, task_timeout_seconds=45)
    else:
        supervisor, _ = mock_supervisor(cache=cache, delay=0.01)
    rows = []
    baseline = None
    baseline_articles = None
    for label, query in (
        ("miss", "Show me five news articles about AI"),
        ("hit", "Show me five news articles about AI"),
        ("refresh", "Refresh five news articles about AI"),
        ("expired", "Show me five news articles about AI"),
    ):
        if label == "expired":
            clock[0] += 121
        result, measured = await execute(supervisor, query)
        articles = result.agent_results[0].structured_data.get("articles", [])
        identifiers = [article["article_url"] for article in articles]
        if baseline is None:
            baseline = identifiers
            baseline_articles = articles
        rows.append({"condition": label, **measured,
                     "identifiers_match_miss": identifiers == baseline,
                     "article_metadata_matches_miss": articles == baseline_articles})
    return rows


def experiment_c():
    parser, planner = IntentParser(), Planner()
    rows = []
    with (HERE / "intent_dataset.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            memory = memory_with_context(row["context"])
            parsed = parser.parse(row["query"], memory)
            plan = planner.plan(parsed, conversation_id=memory.conversation_id)
            domains = {task.domain for task in plan.tasks}
            route = "both" if len(domains) == 2 else next(iter(domains), "none")
            rows.append({**row, "predicted_intent": parsed.intent, "predicted_route": route})
    labels = sorted({row["expected_intent"] for row in rows} | {row["predicted_intent"] for row in rows})
    matrix = {actual: {predicted: 0 for predicted in labels} for actual in labels}
    for row in rows:
        matrix[row["expected_intent"]][row["predicted_intent"]] += 1
    scores = {}
    for label in labels:
        tp = matrix[label][label]
        fp = sum(matrix[other][label] for other in labels if other != label)
        fn = sum(matrix[label][other] for other in labels if other != label)
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        scores[label] = {"precision": precision, "recall": recall,
                         "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0,
                         "support": sum(matrix[label].values())}
    return rows, {
        "sample_count": len(rows),
        "intent_accuracy": sum(r["expected_intent"] == r["predicted_intent"] for r in rows) / len(rows),
        "routing_accuracy": sum(r["expected_route"] == r["predicted_route"] for r in rows) / len(rows),
        "macro_f1": statistics.mean(v["f1"] for v in scores.values()),
        "per_class": scores, "confusion_matrix": matrix,
    }


async def experiment_d():
    supervisor, _ = mock_supervisor()
    scenarios = [
        ("location_inheritance", ["Weather in Almaty", "And tomorrow?"]),
        ("location_change", ["Weather in Almaty", "What about London?"]),
        ("news_inheritance", ["Show me news about AI", "Give me five more"]),
        ("category_change", ["Show me technology news", "What about business?"]),
        ("combined", ["Weather in Almaty and latest news about AI", "And tomorrow?"]),
    ]
    rows = []
    for name, queries in scenarios:
        supervisor.memory.reset()
        for index, query in enumerate(queries):
            result, measured = await execute(supervisor, query)
            task = result.execution_plan.tasks[0].task if result.execution_plan.tasks else None
            passed = result.status in {"success", "partial_success"}
            if index == 1 and name in {"location_inheritance", "combined"}:
                passed = passed and getattr(task, "latitude", None) == LOCATION["latitude"] and task.task_type == "tomorrow_weather"
            if index == 1 and name == "location_change":
                passed = passed and getattr(task, "location", None) == "London" and task.latitude is None
            if index == 1 and name == "news_inheritance":
                passed = passed and getattr(task, "topic", None) == "AI" and result.execution_plan.news_continuation
            if index == 1 and name == "category_change":
                passed = passed and getattr(task, "category", None) == "business"
            rows.append({"scenario": name, "turn": index + 1, "query": query, "passed": passed, **measured})
    supervisor, sessions = mock_supervisor(weather_fault="ambiguous")
    initial, measured = await execute(supervisor, "Weather in Almaty tomorrow")
    rows.append({"scenario": "clarification_resume", "turn": 1,
                 "passed": initial.status == "clarification_required"
                 and supervisor.memory.state.pending_location_clarification is not None, **measured})
    resumed, measured = await execute(supervisor, "1")
    weather_task = resumed.execution_plan.tasks[0].task
    rows.append({"scenario": "clarification_resume", "turn": 2,
                 "passed": resumed.status == "success" and weather_task.latitude == LOCATION["latitude"]
                 and weather_task.task_type == "tomorrow_weather"
                 and supervisor.memory.state.pending_location_clarification is None, **measured})
    supervisor.memory.reset()
    rows.append({"scenario": "reset", "turn": 0, "passed": not supervisor.memory.state.turns})
    first, second = memory_with_context(), ConversationMemory()
    rows.append({"scenario": "session_isolation", "turn": 0,
                 "passed": first.state.weather_context is not None and second.state.weather_context is None})
    return rows


async def experiment_e():
    rows = []
    for count in (12, 6, 5):
        supervisor, _ = mock_supervisor(article_count=count)
        first, _ = await execute(supervisor, "Show me five news articles about AI")
        previous = [a["article_url"] for a in first.agent_results[0].structured_data["articles"]]
        more, _ = await execute(supervisor, "five more")
        result = more.agent_results[0]
        displayed = [a["article_url"] for a in result.structured_data.get("articles", [])]
        metrics = result.structured_data.get("deduplication", {})
        rows.append({
            "candidate_pool": count, "requested": 5, "previous_identifiers": previous,
            "retrieved_candidates": more.evaluation.retrieved_candidate_count,
            "excluded_duplicates": more.evaluation.excluded_duplicate_count,
            "unseen_returned": len(displayed), "identifier_overlap": len(set(previous) & set(displayed)),
            "fulfillment_rate": len(displayed) / 5, "status": more.status, "details": metrics,
        })
    return rows


async def experiment_f():
    rows = []
    for fault in ("transient", "permanent", "exhaustion", "timeout", "malformed", "unavailable"):
        supervisor, sessions = mock_supervisor(news_fault=fault, timeout=0.1)
        result, measured = await execute(supervisor, "Show me five news articles about AI")
        expected = "success" if fault == "transient" else "error"
        rows.append({"scenario": fault, "expected_status": expected,
                     "handled_as_expected": result.status == expected,
                     "provider_attempts": sessions["news"].calls, **measured})
    supervisor, _ = mock_supervisor(news_fault="permanent", memory=memory_with_context())
    result, measured = await execute(supervisor, QUERY)
    rows.append({"scenario": "partial_success", "expected_status": "partial_success",
                 "handled_as_expected": result.status == "partial_success" and any(
                     item.agent_name == "Weather Agent" and item.execution_status == "success"
                     for item in result.agent_results), **measured})
    expired = (await experiment_b())[-1]
    rows.append({"scenario": "cache_expiration", "expected_status": "success",
                 "handled_as_expected": expired["status"] == "success" and any(
                     event["status"] == "expired" for event in expired["cache_events"]),
                 **expired})
    return rows


async def experiment_g():
    rows = []
    cases = (
        ("success", "Show me five news articles about AI", None, "success",
         ["completed", "completed", "completed", "completed", "success"]),
        ("clarification", "And tomorrow?", None, "clarification_required",
         ["clarification_required", "completed", "skipped", "completed", "clarification_required"]),
        ("unsupported", "Translate this sentence", None, "conversational",
         ["completed", "completed", "skipped", "completed", "conversational"]),
        ("partial_success", QUERY, "permanent", "partial_success",
         ["completed", "completed", "completed", "completed", "partial_success"]),
        ("failure", "Show me five news articles about AI", "permanent", "error",
         ["completed", "completed", "completed", "completed", "error"]),
    )
    for label, query, fault, expected_status, expected_stage_outcomes in cases:
        memory = memory_with_context() if label == "partial_success" else ConversationMemory()
        supervisor, sessions = mock_supervisor(memory=memory, news_fault=fault)
        before = len(memory.state.turns)
        result, measured = await execute(supervisor, query)
        stages = [e for e in result.execution_trace.events if e.event_type == "stage"]
        rows.append({
            "scenario": label, "stages": [e.stage for e in stages],
            "stage_outcomes": [e.outcome for e in stages],
            "ordering_correct": [e.stage for e in stages] == ["Perceive", "Plan", "Act", "Learn", "Evaluate"],
            "stage_statuses_correct": [e.outcome for e in stages] == expected_stage_outcomes,
            "one_turn_recorded": len(memory.state.turns) == before + 1,
            "mock_session_calls": sum(session.calls for session in sessions.values()),
            "expected_status": expected_status,
            "outcome_correct": result.status == expected_status,
            "tool_trace_matches_mock_calls": sum(session.calls for session in sessions.values())
            == measured["mock_or_live_mcp_tool_invocations"],
            "memory_updated_as_expected": (
                memory.state.news_context is not None if label == "success"
                else memory.state.news_context is None
            ),
            **measured,
        })
    return rows


def save(name, value):
    (RESULTS / f"{name}.json").write_text(json.dumps(value, indent=2), encoding="utf-8")
    if isinstance(value, list) and value:
        keys = list(dict.fromkeys(key for row in value for key in row))
        with (RESULTS / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=keys)
            writer.writeheader()
            for row in value:
                writer.writerow({key: json.dumps(item) if isinstance(item, (dict, list)) else item
                                 for key, item in row.items()})


async def run(live):
    RESULTS.mkdir(exist_ok=True)
    dataset, scores = experiment_c()
    save("intent_predictions", dataset)
    save("intent_metrics", scores)
    experiment_results = (
        ("parallel_offline", await experiment_a()),
        ("cache_offline", await experiment_b()),
        ("memory_offline", await experiment_d()),
        ("deduplication_offline", await experiment_e()),
        ("faults_offline", await experiment_f()),
        ("lifecycle_offline", await experiment_g()),
    )
    for name, result in experiment_results:
        save(name, result)
        print(f"{name}: {len(result)} observations")
    by_name = dict(experiment_results)
    memory_rows = by_name["memory_offline"]
    scenario_names = {row["scenario"] for row in memory_rows}
    fault_rows = by_name["faults_offline"]
    parallel_rows = by_name["parallel_offline"]
    summary = {
        "offline_parallel_mean_seconds": statistics.mean(
            row["wall_seconds"] for row in parallel_rows if row["strategy"] == "parallel"
        ),
        "offline_sequential_mean_seconds": statistics.mean(
            row["wall_seconds"] for row in parallel_rows if row["strategy"] == "sequential"
        ),
        "offline_mean_paired_speedup": statistics.mean(
            row["paired_speedup"] for row in parallel_rows if row["strategy"] == "parallel"
        ),
        "offline_mean_paired_latency_reduction_percent": statistics.mean(
            row["paired_latency_reduction_percent"] for row in parallel_rows if row["strategy"] == "parallel"
        ),
        "memory_turns_passed": sum(row["passed"] for row in memory_rows if row["turn"] > 0),
        "memory_turns_total": sum(row["turn"] > 0 for row in memory_rows),
        "memory_scenarios_passed": sum(
            all(row["passed"] for row in memory_rows if row["scenario"] == scenario)
            for scenario in scenario_names
        ),
        "memory_scenarios_total": len(scenario_names),
        "fault_scenarios_handled": sum(row["handled_as_expected"] for row in fault_rows),
        "fault_scenarios_total": len(fault_rows),
        "transient_recovery_rate": sum(
            row["status"] == "success" for row in fault_rows if row["scenario"] == "transient"
        ) / sum(row["scenario"] == "transient" for row in fault_rows),
    }
    if live:
        live_rows = await experiment_a(2, live=True)
        save("parallel_live", live_rows)
        print(f"parallel_live: {len(live_rows)} observations")
        live_cache = await experiment_b(live=True)
        save("cache_live", live_cache)
        print(f"cache_live: {len(live_cache)} observations")
        summary["live_parallel_mean_seconds"] = statistics.mean(
            row["wall_seconds"] for row in live_rows if row["strategy"] == "parallel"
        )
        summary["live_sequential_mean_seconds"] = statistics.mean(
            row["wall_seconds"] for row in live_rows if row["strategy"] == "sequential"
        )
        summary["live_mean_paired_speedup"] = statistics.mean(
            row["paired_speedup"] for row in live_rows if row["strategy"] == "parallel"
        )
        summary["live_mean_paired_latency_reduction_percent"] = statistics.mean(
            row["paired_latency_reduction_percent"] for row in live_rows if row["strategy"] == "parallel"
        )
    save("summary", summary)
    save("environment", {"python": sys.version, "platform": platform.platform(),
                         "processor": platform.processor(), "live_enabled": live})
    print(f"Intent accuracy: {scores['intent_accuracy']:.3f}; macro-F1: {scores['macro_f1']:.3f}; "
          f"routing accuracy: {scores['routing_accuracy']:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Also run two paired live provider trials.")
    args = parser.parse_args()
    asyncio.run(run(args.live))


if __name__ == "__main__":
    main()
