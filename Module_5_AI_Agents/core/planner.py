"""Deterministic decomposition of parsed intents into agent tasks."""

from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from agents.news_agent import NewsTask
from agents.weather_agent import WeatherTask
from core.intent_parser import ParsedIntent

ExecutionStrategy = Literal[
    "single_agent",
    "sequential",
    "parallel",
    "no_execution",
]
TaskDomain = Literal["weather", "news"]
AgentTaskModel = WeatherTask | NewsTask


class PlannedTask(BaseModel):
    """One validated agent task and any prerequisite planned-task identifiers."""

    model_config = ConfigDict(extra="forbid")

    domain: TaskDomain
    task: AgentTaskModel
    depends_on: list[str] = Field(default_factory=list)


class ExecutionPlan(BaseModel):
    """Inspectable plan for routing one user query without hidden execution."""

    model_config = ConfigDict(extra="forbid")

    plan_id: str = Field(default_factory=lambda: uuid4().hex)
    conversation_id: str
    original_query: str
    intent: str
    strategy: ExecutionStrategy
    tasks: list[PlannedTask] = Field(default_factory=list)
    requested_article_count: int | None = Field(default=None, ge=1, le=20)
    news_continuation: bool = False
    missing_required_parameters: list[str] = Field(default_factory=list)
    clarification_required: bool = False
    user_response: str | None = None
    decisions: list[str] = Field(default_factory=list)


class Planner:
    """Build deterministic weather/news plans from a typed ParsedIntent."""

    def __init__(
        self, *, default_strategy: Literal["parallel", "sequential"] = "parallel"
    ) -> None:
        """Set the execution strategy used when a query contains both domains."""
        self.default_strategy = default_strategy

    def plan(
        self,
        parsed_intent: ParsedIntent,
        *,
        conversation_id: str,
        strategy: Literal["parallel", "sequential"] | None = None,
    ) -> ExecutionPlan:
        """Validate task parameters and return an ordered, inspectable plan."""
        decisions: list[str] = []
        missing = list(parsed_intent.missing_required_parameters)
        tasks: list[PlannedTask] = []
        requested_article_count = (
            (parsed_intent.article_limit or 5)
            if parsed_intent.intent in {"news", "both"}
            else None
        )

        if parsed_intent.intent in {"weather", "both"}:
            weather_task = self._weather_task(parsed_intent, missing)
            if weather_task is not None:
                tasks.append(PlannedTask(domain="weather", task=weather_task))
                decisions.append("created-weather-task")
            elif "location" not in missing:
                missing.append("location")

        if parsed_intent.intent in {"news", "both"}:
            news_task = self._news_task(parsed_intent, missing)
            if news_task is not None:
                tasks.append(PlannedTask(domain="news", task=news_task))
                decisions.append("created-news-task")

        response: str | None = None
        if parsed_intent.intent == "greeting":
            response = "Hello! I can help with current weather, forecasts, and recent news."
            decisions.append("handled-greeting-without-agent")
        elif parsed_intent.intent == "help":
            response = (
                "Ask me about weather in a city, a forecast or rain probability, "
                "latest headlines, a news topic, or a category."
            )
            decisions.append("handled-help-without-agent")
        elif parsed_intent.intent == "unsupported":
            response = (
                "I can help with weather forecasts and recent news. "
                "Please ask about one of those topics."
            )
            decisions.append("handled-unsupported-request-without-agent")
        elif parsed_intent.intent == "clarification":
            response = _clarification_prompt(missing)
            decisions.append("requested-clarification-without-agent")

        if tasks:
            if len(tasks) == 1:
                selected_strategy: ExecutionStrategy = "single_agent"
            else:
                selected_strategy = strategy or self.default_strategy
            decisions.append(f"execution-strategy:{selected_strategy}")
        else:
            selected_strategy = "no_execution"

        if missing:
            decisions.append("required-parameters-missing")
            if response is None:
                response = _clarification_prompt(missing)

        return ExecutionPlan(
            conversation_id=conversation_id,
            original_query=parsed_intent.original_query,
            intent=parsed_intent.intent,
            strategy=selected_strategy,
            tasks=tasks,
            requested_article_count=requested_article_count,
            news_continuation=parsed_intent.additional_articles_requested,
            missing_required_parameters=list(dict.fromkeys(missing)),
            clarification_required=bool(
                parsed_intent.clarification_required or missing
            ),
            user_response=response,
            decisions=decisions,
        )

    @staticmethod
    def _weather_task(
        parsed: ParsedIntent, missing: list[str]
    ) -> WeatherTask | None:
        """Construct a weather task using only explicit or inherited values."""
        task_type = parsed.weather_task_type or "current_weather"
        common = {
            "task_type": task_type,
            "country_code": parsed.country_code,
            "country": parsed.country,
            "admin1": parsed.admin1,
            "timezone": parsed.timezone,
            "forecast_days": parsed.forecast_days,
            "refresh": parsed.refresh_requested,
        }
        if parsed.latitude is not None or parsed.longitude is not None:
            if parsed.latitude is None or parsed.longitude is None:
                missing.append("confirmed_location_coordinates")
                return None
            return WeatherTask(
                location_name=parsed.location or "Confirmed location",
                latitude=parsed.latitude,
                longitude=parsed.longitude,
                **common,
            )
        if not parsed.location:
            if "location" not in missing:
                missing.append("location")
            return None
        return WeatherTask(location=parsed.location, **common)

    @staticmethod
    def _news_task(
        parsed: ParsedIntent, missing: list[str]
    ) -> NewsTask | None:
        """Construct the matching news task, keeping locale fields domain-specific."""
        operation = parsed.news_operation or "latest_headlines"
        common = {
            "limit": (
                20
                if parsed.additional_articles_requested
                else parsed.article_limit or 5
            ),
            "language": parsed.language or "en",
            "country": parsed.news_country or "US",
            "refresh": parsed.refresh_requested,
        }
        if operation == "topic_search":
            if not parsed.news_topic:
                if "news_topic" not in missing:
                    missing.append("news_topic")
                return None
            return NewsTask(
                task_type=operation,
                topic=parsed.news_topic,
                **common,
            )
        if operation == "category_news":
            if not parsed.news_category:
                if "news_category" not in missing:
                    missing.append("news_category")
                return None
            return NewsTask(
                task_type=operation,
                category=parsed.news_category,
                **common,
            )
        return NewsTask(task_type="latest_headlines", **common)


def _clarification_prompt(missing: list[str]) -> str:
    """Return a short deterministic question for required missing parameters."""
    if "location" in missing:
        return "Which city or location would you like the weather for?"
    if "unique_location_candidate" in missing:
        return "Please choose one of the listed locations by number or name."
    if "news_topic" in missing:
        return "What news topic should I search for?"
    if "news_category" in missing:
        return "Which news category would you like?"
    return "Could you clarify what you would like me to do?"
