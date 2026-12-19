"""Explainable rule-based parsing of English weather and news requests."""

import re
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agents.weather_agent import WeatherTaskType
from core.memory import ConversationMemory, ConversationState

IntentType = Literal[
    "weather",
    "news",
    "both",
    "clarification",
    "greeting",
    "help",
    "unsupported",
]
NewsOperation = Literal["latest_headlines", "topic_search", "category_news"]

GREETING_RE = re.compile(
    r"^(?:hi|hello|hey|good morning|good afternoon|good evening|howdy)[!. ]*$",
    re.IGNORECASE,
)
HELP_RE = re.compile(r"^(?:help|what can you do|show help)[?.! ]*$", re.IGNORECASE)
WEATHER_REQUEST_RE = re.compile(
    r"\b(?:"
    r"(?:current|today(?:'s)?|tomorrow(?:'s)?)\s+weather|"
    r"weather\s+(?:in|for|at|today|tomorrow|this|next|forecast)|"
    r"weather forecast|"
    r"today(?:'s)? forecast|"
    r"forecast\s+(?:in|for|at|today|tomorrow|this|next)|"
    r"(?:what(?:'s| is) the )?weather\b|"
    r"will it (?:rain|snow)|is it (?:raining|snowing)|"
    r"chance of (?:rain|snow)|precipitation probability|"
    r"temperature\s+(?:in|for|at)|"
    r"should i (?:bring|wear|pack)|"
    r"weather-based recommendations?"
    r")\b",
    re.IGNORECASE,
)
WEATHER_ACTION_RE = re.compile(
    r"\b(?:weather\s+(?:in|for|at|today|tomorrow|forecast)|"
    r"weather forecast|forecast\s+(?:in|for|at)|"
    r"will it (?:rain|snow)|is it (?:raining|snowing)|"
    r"chance of (?:rain|snow)|precipitation probability|"
    r"temperature\s+(?:in|for|at)|should i (?:bring|wear|pack))\b",
    re.IGNORECASE,
)
NEWS_REQUEST_RE = re.compile(
    r"\b(?:news|headlines?|articles?|stories|what(?:'s| is) happening)\b",
    re.IGNORECASE,
)
NEWS_QUERY_RE = re.compile(
    r"\b(?:news|headlines?|articles?|stories)\s+(?:about|on|for|in)\b",
    re.IGNORECASE,
)
NEWS_MARKER_RE = re.compile(
    r"\b(?:latest\s+)?(?:news|headlines?|articles?|stories)\b|"
    r"\bwhat(?:'s| is) happening\b",
    re.IGNORECASE,
)
LOCATION_RE = re.compile(
    r"\b(?:in|for|at)\s+([A-Za-z][A-Za-z ,. '-]{0,80})",
    re.IGNORECASE,
)
COUNTRY_CODES = {
    "united states": "US",
    "usa": "US",
    "us": "US",
    "united kingdom": "GB",
    "uk": "GB",
    "great britain": "GB",
    "canada": "CA",
    "australia": "AU",
    "kazakhstan": "KZ",
    "france": "FR",
    "germany": "DE",
    "italy": "IT",
    "spain": "ES",
    "japan": "JP",
    "india": "IN",
    "china": "CN",
    "russia": "RU",
    "brazil": "BR",
    "mexico": "MX",
    "ukraine": "UA",
    "netherlands": "NL",
    "turkey": "TR",
}
CATEGORY_ALIASES = {
    "tech": "technology",
    "technology": "technology",
    "business": "business",
    "finance": "business",
    "sports": "sports",
    "sport": "sports",
    "science": "science",
    "health": "health",
    "entertainment": "entertainment",
    "world": "world",
    "politics": "politics",
}
NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


class ParsedIntent(BaseModel):
    """Typed parse output, including explicit/inherited values and evidence."""

    model_config = ConfigDict(extra="forbid")

    original_query: str
    intent: IntentType
    weather_task_type: WeatherTaskType | None = None
    news_operation: NewsOperation | None = None
    location: str | None = None
    country_code: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    country: str | None = None
    admin1: str | None = None
    timezone: str | None = None
    forecast_days: int | None = Field(default=None, ge=2, le=16)
    news_topic: str | None = None
    news_category: str | None = None
    article_limit: int | None = Field(default=None, ge=1, le=20)
    language: str | None = None
    news_country: str | None = None
    explicitly_supplied_parameters: dict[str, Any] = Field(default_factory=dict)
    inherited_parameters: dict[str, Any] = Field(default_factory=dict)
    missing_required_parameters: list[str] = Field(default_factory=list)
    clarification_required: bool = False
    additional_articles_requested: bool = False
    duplicate_exclusion_implemented: bool = False
    refresh_requested: bool = False
    matched_rules: list[str] = Field(default_factory=list)

    @property
    def domains(self) -> tuple[str, ...]:
        """Return the domain set represented by the detected intent."""
        if self.intent == "both":
            return ("weather", "news")
        if self.intent in ("weather", "news"):
            return (self.intent,)
        return ()


class IntentParser:
    """Parse common English requests with transparent keyword and phrase rules."""

    def parse(
        self,
        query: str,
        memory: ConversationMemory | ConversationState | None = None,
    ) -> ParsedIntent:
        """Detect a supported intent and inherit only relevant session context."""
        original_query = query if isinstance(query, str) else ""
        normalized = original_query.strip()
        if not normalized:
            return ParsedIntent(
                original_query=original_query,
                intent="clarification",
                clarification_required=True,
                missing_required_parameters=["request"],
                matched_rules=["empty-input"],
            )
        if GREETING_RE.fullmatch(normalized):
            return ParsedIntent(
                original_query=original_query,
                intent="greeting",
                matched_rules=["greeting"],
            )
        if HELP_RE.fullmatch(normalized):
            return ParsedIntent(
                original_query=original_query,
                intent="help",
                matched_rules=["help-request"],
            )

        state = _get_state(memory)
        if state is not None and state.pending_location_clarification is not None:
            is_new_domain_request = bool(
                WEATHER_ACTION_RE.search(normalized)
                or NEWS_MARKER_RE.search(normalized)
            ) and not re.match(
                r"^(?:the\s+)?one\s+in\b|^(?:select|choose)\b",
                normalized,
                re.IGNORECASE,
            )
            selection = (
                memory.try_resolve_location_selection(normalized)
                if isinstance(memory, ConversationMemory)
                and not is_new_domain_request
                else None
            )
            if selection is not None:
                if selection.status == "selected":
                    candidate = selection.candidate
                    pending = selection.pending
                    inherited = {
                        "location": candidate.name,
                        "latitude": candidate.latitude,
                        "longitude": candidate.longitude,
                        "country_code": candidate.country_code,
                        "country": candidate.country,
                        "admin1": candidate.admin1,
                        "timezone": candidate.timezone,
                        "weather_task_type": pending.weather_task_type,
                        "forecast_days": pending.forecast_days,
                    }
                    return ParsedIntent(
                        original_query=original_query,
                        intent="weather",
                        weather_task_type=pending.weather_task_type,
                        location=candidate.name,
                        country_code=candidate.country_code,
                        latitude=candidate.latitude,
                        longitude=candidate.longitude,
                        country=candidate.country,
                        admin1=candidate.admin1,
                        timezone=candidate.timezone,
                        forecast_days=pending.forecast_days,
                        explicitly_supplied_parameters={
                            "location_selection": normalized,
                            "selected_candidate": candidate.model_dump(mode="json"),
                        },
                        inherited_parameters=inherited,
                        matched_rules=["pending-location-candidate-selected"],
                    )
                if selection.status == "unresolved":
                    return ParsedIntent(
                        original_query=original_query,
                        intent="clarification",
                        clarification_required=True,
                        missing_required_parameters=["unique_location_candidate"],
                        explicitly_supplied_parameters={"candidate_selection": normalized},
                        inherited_parameters={
                            "pending_location": state.pending_location_clarification.requested_location
                        },
                        matched_rules=["pending-location-selection-unresolved"],
                    )

        if _is_followup(normalized):
            inherited_parse = self._parse_followup(normalized, state)
            if inherited_parse is not None:
                return inherited_parse

        weather_match = bool(WEATHER_REQUEST_RE.search(normalized))
        news_match = bool(NEWS_REQUEST_RE.search(normalized))
        news_topic_phrase = bool(NEWS_QUERY_RE.search(normalized))
        weather_action = WEATHER_ACTION_RE.search(normalized)
        if news_topic_phrase and weather_action:
            topic_start = NEWS_QUERY_RE.search(normalized).end()
            separated_domain = bool(
                re.search(r"\band\b", normalized[topic_start : weather_action.start()], re.I)
            )
            if weather_action.start() >= topic_start and not separated_domain:
                weather_match = False
        elif news_topic_phrase:
            weather_match = False

        if weather_match and news_match:
            intent: IntentType = "both"
        elif weather_match:
            intent = "weather"
        elif news_match:
            intent = "news"
        elif _is_contextual_followup(normalized):
            contextual = self._parse_followup(normalized, state)
            if contextual is not None:
                return contextual
            return ParsedIntent(
                original_query=original_query,
                intent="clarification",
                clarification_required=True,
                missing_required_parameters=["conversation_context"],
                matched_rules=["ambiguous-followup-without-context"],
            )
        else:
            return ParsedIntent(
                original_query=original_query,
                intent="unsupported",
                matched_rules=["no-supported-domain-rule"],
            )

        if (
            state is not None
            and state.pending_location_clarification is not None
            and isinstance(memory, ConversationMemory)
        ):
            memory.clear_pending_clarification()

        params: dict[str, Any] = {}
        inherited: dict[str, Any] = {}
        evidence: list[str] = []
        explicit_weather_segment = _weather_segment(normalized)
        if intent in ("weather", "both"):
            weather_task_type, forecast_days, weather_rules = _weather_request_type(
                explicit_weather_segment
            )
            params["weather_task_type"] = weather_task_type
            if _extract_forecast_days(explicit_weather_segment) is not None:
                params["forecast_days"] = forecast_days
            evidence.extend(weather_rules)
            location, country_code = _extract_location(explicit_weather_segment)
            if location:
                params["location"] = location
                if country_code:
                    params["country_code"] = country_code
                    evidence.append("explicit-country-code")
                if (
                    state is not None
                    and state.weather_context is not None
                    and weather_task_type == "current_weather"
                    and weather_rules == ["default-current-weather"]
                ):
                    previous = state.weather_context
                    weather_task_type = previous.task_type or weather_task_type
                    forecast_days = previous.forecast_days
                    inherited["weather_task_type"] = weather_task_type
                    if forecast_days is not None:
                        inherited["forecast_days"] = forecast_days
                    evidence.append("previous-weather-period-inherited")
            elif state is not None and state.weather_context is not None:
                _inherit_weather(inherited, state.weather_context)
                if forecast_days is None:
                    forecast_days = state.weather_context.forecast_days
                    if forecast_days is not None:
                        inherited["forecast_days"] = forecast_days
                if weather_task_type == "current_weather":
                    weather_task_type = state.weather_context.task_type or weather_task_type
                    inherited["weather_task_type"] = weather_task_type
                evidence.append("weather-context-inherited")
            if not location and not inherited.get("location"):
                params["weather_task_type"] = weather_task_type

        news_topic: str | None = None
        news_category: str | None = None
        news_operation: NewsOperation | None = None
        article_limit: int | None = None
        language: str | None = None
        news_country: str | None = None
        additional_articles = False
        refresh_requested = bool(
            re.search(
                r"\b(?:refresh|force\s+refresh|fetch\s+fresh|fresh\s+data|reload)\b",
                normalized,
                re.IGNORECASE,
            )
        )
        if refresh_requested:
            evidence.append("explicit-cache-refresh")
        if intent in ("news", "both"):
            news_segment = _news_segment(normalized)
            news_topic, news_category, news_operation, article_limit, news_rules = (
                _extract_news_parameters(news_segment)
            )
            evidence.extend(news_rules)
            explicit_fresh_search = bool(
                re.search(
                    r"\b(?:search|find|look up|start a fresh search|new search)\b",
                    news_segment,
                    re.IGNORECASE,
                )
            )
            additional_articles = bool(
                re.search(r"\b(?:more|another|additional)\b", news_segment, re.I)
                and (
                    re.search(r"\b(?:news|articles?|headlines?|stories)\b", news_segment, re.I)
                    or (
                        state is not None
                        and state.news_context is not None
                    )
                )
                and not explicit_fresh_search
            )
            if news_topic:
                params["news_topic"] = news_topic
            if news_category:
                params["news_category"] = news_category
            if article_limit is not None:
                params["article_limit"] = article_limit
            if additional_articles:
                params["additional_articles_requested"] = True
                evidence.append("additional-articles-requested")
            elif explicit_fresh_search:
                evidence.append("explicit-fresh-news-search")
            language, news_country = _extract_news_locale(news_segment)
            if language:
                params["language"] = language
            if news_country:
                params["news_country"] = news_country
            if (
                not news_topic
                and not news_category
                and state is not None
                and state.news_context is not None
                and (additional_articles or _news_followup(normalized))
            ):
                news_topic = state.news_context.topic
                news_category = state.news_context.category
                language = language or state.news_context.language
                news_country = news_country or state.news_context.country
                if article_limit is None:
                    article_limit = state.news_context.limit
                inherited.update(
                    {
                        "news_topic": news_topic,
                        "news_category": news_category,
                        "language": language,
                        "news_country": news_country,
                        "article_limit": article_limit,
                    }
                )
                if news_topic:
                    news_operation = "topic_search"
                elif news_category:
                    news_operation = "category_news"
                else:
                    news_operation = "latest_headlines"
                evidence.append("news-context-inherited")

        missing: list[str] = []
        if intent in ("weather", "both") and not (
            params.get("location") or inherited.get("location")
        ):
            missing.append("location")
        clarification = bool(missing)
        if missing:
            evidence.append("required-location-missing")

        return ParsedIntent(
            original_query=original_query,
            intent=intent,
            weather_task_type=(
                params.get("weather_task_type") or inherited.get("weather_task_type")
            ),
            news_operation=news_operation,
            location=params.get("location") or inherited.get("location"),
            country_code=params.get("country_code") or inherited.get("country_code"),
            latitude=inherited.get("latitude"),
            longitude=inherited.get("longitude"),
            country=inherited.get("country"),
            admin1=inherited.get("admin1"),
            timezone=inherited.get("timezone"),
            forecast_days=(
                params.get("forecast_days")
                or inherited.get("forecast_days")
            ),
            news_topic=news_topic,
            news_category=news_category,
            article_limit=article_limit,
            language=language,
            news_country=news_country,
            explicitly_supplied_parameters=params,
            inherited_parameters=inherited,
            missing_required_parameters=missing,
            clarification_required=clarification,
            additional_articles_requested=additional_articles,
            refresh_requested=refresh_requested,
            matched_rules=evidence,
        )

    def _parse_followup(
        self, query: str, state: ConversationState | None
    ) -> ParsedIntent | None:
        """Resolve terse follow-ups against the corresponding domain context."""
        if state is None:
            return None
        is_weather = bool(
            re.search(
                r"\b(?:tomorrow|today|forecast|weather|rain|snow|temperature)\b",
                query,
                re.IGNORECASE,
            )
        )
        is_news = _news_followup(query)
        if (
            state.news_context is not None
            and re.match(r"^(?:what|how) about\b", query, re.IGNORECASE)
        ):
            about = re.sub(
                r"^(?:what|how) about\s+", "", query, flags=re.IGNORECASE
            ).strip(" ?!.")
            category = next(
                (
                    canonical
                    for alias, canonical in CATEGORY_ALIASES.items()
                    if re.fullmatch(re.escape(alias), about, re.IGNORECASE)
                ),
                None,
            )
            if category:
                context = state.news_context
                return ParsedIntent(
                    original_query=query,
                    intent="news",
                    news_operation="category_news",
                    news_category=category,
                    article_limit=context.limit,
                    language=context.language,
                    news_country=context.country,
                    explicitly_supplied_parameters={"news_category": category},
                    inherited_parameters={
                        "article_limit": context.limit,
                        "language": context.language,
                        "news_country": context.country,
                    },
                    matched_rules=["explicit-category-followup"],
                )
        if (
            state.weather_context is not None
            and re.match(r"^(?:what|how) about\b", query, re.IGNORECASE)
        ):
            new_location = re.sub(
                r"^(?:what|how) about\s+", "", query, flags=re.IGNORECASE
            ).strip(" ?!.")
            if new_location and not re.search(
                r"\b(?:business|technology|tech|sports?|science|health|politics|world)\b",
                new_location,
                re.IGNORECASE,
            ):
                context = state.weather_context
                country_code = next(
                    (
                        code
                        for country, code in COUNTRY_CODES.items()
                        if new_location.casefold().endswith(country)
                    ),
                    None,
                )
                if country_code:
                    new_location = re.sub(
                        r",?\s+" + re.escape(
                            next(
                                country
                                for country, code in COUNTRY_CODES.items()
                                if code == country_code
                            )
                        ) + r"$",
                        "",
                        new_location,
                        flags=re.IGNORECASE,
                    ).strip()
                return ParsedIntent(
                    original_query=query,
                    intent="weather",
                    weather_task_type=context.task_type or "current_weather",
                    location=new_location,
                    country_code=country_code,
                    forecast_days=context.forecast_days,
                    explicitly_supplied_parameters={
                        "location": new_location,
                        **({"country_code": country_code} if country_code else {}),
                    },
                    inherited_parameters={
                        "weather_task_type": context.task_type,
                        "forecast_days": context.forecast_days,
                    },
                    matched_rules=["explicit-new-location-followup"],
                )
        if (
            state.news_context is not None
            and re.search(r"\b(?:more|another|additional)\b", query, re.IGNORECASE)
        ):
            is_news = True
        if is_weather and state.weather_context is not None:
            context = state.weather_context
            task_type, days, rules = _weather_request_type(query)
            if task_type == "current_weather":
                task_type = context.task_type or "current_weather"
                days = context.forecast_days
                rules = ["weather-context-period-inherited"]
            values = _weather_context_values(context)
            values["weather_task_type"] = task_type
            if days is not None:
                values["forecast_days"] = days
            return ParsedIntent(
                original_query=query,
                intent="weather",
                weather_task_type=task_type,
                location=context.location_name,
                country_code=context.country_code,
                latitude=context.latitude,
                longitude=context.longitude,
                country=context.country,
                admin1=context.admin1,
                timezone=context.timezone,
                forecast_days=days,
                inherited_parameters=values,
                missing_required_parameters=(
                    [] if context.location_name or context.latitude is not None else ["location"]
                ),
                clarification_required=not (
                    context.location_name or context.latitude is not None
                ),
                matched_rules=["weather-followup", *rules],
            )
        if is_news and state.news_context is not None:
            context = state.news_context
            limit, more = _extract_count(query), bool(
                re.search(r"\b(?:more|another|additional)\b", query, re.I)
            )
            if limit is None:
                limit = context.limit
            operation: NewsOperation = (
                "topic_search"
                if context.topic
                else "category_news"
                if context.category
                else "latest_headlines"
            )
            inherited = {
                "news_topic": context.topic,
                "news_category": context.category,
                "article_limit": context.limit,
                "language": context.language,
                "news_country": context.country,
            }
            explicit = {"article_limit": limit} if _extract_count(query) else {}
            if more:
                explicit["additional_articles_requested"] = True
            return ParsedIntent(
                original_query=query,
                intent="news",
                news_operation=operation,
                news_topic=context.topic,
                news_category=context.category,
                article_limit=limit,
                language=context.language,
                news_country=context.country,
                explicitly_supplied_parameters=explicit,
                inherited_parameters=inherited,
                additional_articles_requested=more,
                matched_rules=[
                    "news-followup",
                    *(
                        ["additional-articles-requested-no-deduplication-guarantee"]
                        if more
                        else []
                    ),
                ],
            )
        if is_weather or is_news:
            missing = "weather_location" if is_weather else "news_context"
            return ParsedIntent(
                original_query=query,
                intent="clarification",
                clarification_required=True,
                missing_required_parameters=[missing],
                matched_rules=["followup-missing-context"],
            )
        return None


def _get_state(
    memory: ConversationMemory | ConversationState | None,
) -> ConversationState | None:
    """Read an immutable snapshot from a memory service or accept a state model."""
    if isinstance(memory, ConversationMemory):
        return memory.snapshot()
    if isinstance(memory, ConversationState):
        return memory
    return None


def _is_followup(query: str) -> bool:
    """Identify short continuation requests that rely on conversation context."""
    contains_explicit_domain = bool(
        WEATHER_REQUEST_RE.search(query) or NEWS_REQUEST_RE.search(query)
    )
    if contains_explicit_domain:
        return False
    return bool(
        re.match(
            r"^(?:and|what about|how about|give me|show me)\b",
            query.strip(),
            re.IGNORECASE,
        )
        or re.fullmatch(
            r"(?:tomorrow|today|next \d+ days?|the first one|the second one|"
            r"the third one|the one in .+|\d+|"
            r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+more)[?.! ]*",
            query.strip(),
            re.IGNORECASE,
        )
    )


def _is_contextual_followup(query: str) -> bool:
    """Catch pronoun/continuation phrases not recognized as standalone intent."""
    return bool(
        re.match(
            r"^(?:and|what about|how about|give me \d+ more|"
            r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+more)\b",
            query,
            re.I,
        )
    )


def _news_followup(query: str) -> bool:
    """Recognize common continuation requests for an existing news context."""
    return bool(
        (
            re.search(
                r"\b(?:more|another|additional|headlines?|news|articles?)\b",
                query,
                re.I,
            )
            or re.search(
                r"\b(?:business|technology|tech|sports?|science|health|politics|world)\b",
                query,
                re.I,
            )
        )
        and not re.search(r"\b(?:weather|tomorrow|rain|snow|forecast)\b", query, re.I)
    )


def _weather_segment(query: str) -> str:
    """Exclude a trailing news request before extracting the weather location."""
    weather = WEATHER_ACTION_RE.search(query)
    news = NEWS_MARKER_RE.search(query)
    separators = list(re.finditer(r"\band\b", query, re.IGNORECASE))
    if weather and news and weather.start() < news.start():
        between = [
            separator
            for separator in separators
            if weather.end() <= separator.start() < news.start()
        ]
        if between:
            return query[: between[-1].start()].strip(" ,")
    if weather and news and news.start() < weather.start():
        between = [
            separator
            for separator in separators
            if news.end() <= separator.start() < weather.start()
        ]
        if between:
            return query[between[-1].end() :].strip(" ,")
    # A comma may introduce a news clause without an explicit conjunction.
    comma_news = re.search(
        r",\s*(?=(?:the\s+)?(?:latest\s+)?(?:news|headlines?|articles?|stories)\b)",
        query,
        re.IGNORECASE,
    )
    return query[: comma_news.start()] if comma_news else query


def _news_segment(query: str) -> str:
    """Isolate a news clause so its topic cannot become a weather location."""
    weather = WEATHER_ACTION_RE.search(query)
    news = NEWS_MARKER_RE.search(query)
    separators = list(re.finditer(r"\band\b", query, re.IGNORECASE))
    if weather and news and weather.start() < news.start():
        between = [
            separator
            for separator in separators
            if weather.end() <= separator.start() < news.start()
        ]
        if between:
            return query[between[-1].end() :].strip(" ,")
    if weather and news and news.start() < weather.start():
        between = [
            separator
            for separator in separators
            if news.end() <= separator.start() < weather.start()
        ]
        if between:
            return query[: between[-1].start()].strip(" ,")
    news_match = NEWS_MARKER_RE.search(query)
    if news_match:
        prefix = query[: news_match.start()]
        if WEATHER_ACTION_RE.search(prefix):
            separator = list(
                re.finditer(r"\band\b", prefix, re.IGNORECASE)
            )
            if separator:
                return query[separator[-1].end() :].strip(" ,")
            return query[news_match.start() :]
    weather_after_news = re.search(
        r"\s+and\s+(?=(?:what(?:'s| is) the )?weather\b|"
        r"forecast\b|will it (?:rain|snow)|is it (?:raining|snowing))",
        query,
        re.IGNORECASE,
    )
    if weather_after_news and NEWS_MARKER_RE.search(query[: weather_after_news.start()]):
        return query[: weather_after_news.start()]
    return query


def _weather_request_type(
    query: str,
) -> tuple[WeatherTaskType, int | None, list[str]]:
    """Choose a supported weather operation based on explicit temporal phrases."""
    lowered = query.casefold()
    day_count = _extract_forecast_days(query)
    if re.search(r"\b(?:precipitation probability|chance of rain|chance of snow|"
                 r"how likely.*(?:rain|snow)|(?:rain|snow).*chance|"
                 r"will it (?:rain|snow)|is it (?:raining|snowing))\b", lowered):
        return "precipitation_probability", 2, ["precipitation-question"]
    if re.search(r"\b(?:recommend|should i|umbrella|what to wear|clothing|dress)\b", lowered):
        return "recommendations", 2, ["weather-recommendation-question"]
    if re.search(r"\b(?:\d+\s*[- ]?days?|next \d+ days?|week|multi[- ]day)\b", lowered):
        return "multi_day_forecast", day_count or 7, ["multi-day-forecast"]
    if re.search(r"\b(?:tomorrow|next day)\b", lowered):
        return "tomorrow_weather", 2, ["tomorrow-forecast"]
    if re.search(
        r"\b(?:today(?:'s)? forecast|forecast for today)\b",
        lowered,
    ):
        return "today_weather", 2, ["today-forecast"]
    if re.search(r"\b(?:today|current|right now|currently)\b", lowered):
        return "current_weather", 2, ["current-weather"]
    if re.search(r"\b(?:forecast|outlook)\b", lowered):
        return "multi_day_forecast", day_count or 7, ["forecast-request"]
    return "current_weather", 2, ["default-current-weather"]


def _extract_forecast_days(query: str) -> int | None:
    """Read bounded explicit day counts from common forecast phrasing."""
    match = re.search(
        r"\b(?:next\s+)?(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
        r"\s*[- ]?days?\b|\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
        r"\s*[- ]?day forecast\b",
        query,
        re.IGNORECASE,
    )
    if not match:
        return 7 if re.search(r"\b(?:week|weekly)\b", query, re.I) else None
    value = match.group(1) or match.group(2)
    count = int(value) if value.isdigit() else NUMBER_WORDS[value.casefold()]
    return max(2, min(16, count))


def _extract_location(query: str) -> tuple[str | None, str | None]:
    """Extract a weather-place phrase, trimming temporal and news clauses."""
    matches = list(LOCATION_RE.finditer(query))
    if not matches:
        return None, None
    match = matches[-1]
    value = match.group(1)
    if re.match(r"\d+\s+(?:day|days|week|weeks)\b", value, re.IGNORECASE):
        next_location = next(
            (
                item
                for item in matches
                if item.start() > match.start()
                and not re.match(
                    r"\d+\s+(?:day|days|week|weeks)\b",
                    item.group(1),
                    re.IGNORECASE,
                )
            ),
            None,
        )
        if next_location:
            value = next_location.group(1)
    value = re.split(
        r"\b(?:today|tomorrow|tonight|currently|right now|this week|next week|"
        r"forecast|weather|temperature|rain|snow|precipitation)\b",
        value,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    value = value.strip(" ,.!?;:")
    value = re.sub(r"\s+(?:for|in|at)$", "", value, flags=re.IGNORECASE).strip()
    if not value:
        return None, None
    country_code = None
    lowered = value.casefold()
    for country, code in sorted(COUNTRY_CODES.items(), key=lambda item: -len(item[0])):
        suffix = f", {country}"
        if lowered.endswith(suffix):
            value = value[: -len(suffix)].strip()
            country_code = code
            break
        if lowered.endswith(f" {country}") and country not in {"us", "uk"}:
            value = value[: -len(country)].strip()
            country_code = code
            break
    return value or None, country_code


def _extract_count(query: str) -> int | None:
    """Extract requested article counts and clamp them to the MCP supported range."""
    match = re.search(
        r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b"
        r"\s+(?:(?:[a-z]+\s+){0,3})?(?:more\s+)?"
        r"(?:news\s+)?(?:headlines?|articles?|stories|items)\b",
        query,
        re.IGNORECASE,
    )
    if not match:
        match = re.search(
            r"^\s*(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
            r"\s+more\b",
            query,
            re.IGNORECASE,
        )
    if not match:
        match = re.search(
            r"\b(?:give|show|find|get)\s+(?:me\s+)?"
            r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b",
            query,
            re.IGNORECASE,
        )
    if not match:
        return None
    value = match.group(1)
    count = int(value) if value.isdigit() else NUMBER_WORDS[value.casefold()]
    return max(1, min(20, count))


def _extract_news_parameters(
    query: str,
) -> tuple[str | None, str | None, NewsOperation, int | None, list[str]]:
    """Extract topic/category/count and select the news MCP operation."""
    evidence: list[str] = []
    count = _extract_count(query)
    if count is not None:
        evidence.append("article-count")

    category: str | None = None
    for alias, canonical in CATEGORY_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", query, re.IGNORECASE):
            category = canonical
            evidence.append(f"news-category:{canonical}")
            break

    topic: str | None = None
    topic_match = re.search(
        r"\b(?:news|headlines?|articles?|stories)\s+(?:about|on)\s+"
        r"(.+?)(?=\s+(?:and\s+)?(?:the\s+)?(?:latest\s+)?"
        r"(?:weather|forecast|news|headlines?)\b|[,;.!?]|$)",
        query,
        re.IGNORECASE,
    )
    if topic_match:
        topic = topic_match.group(1).strip(" '\"")
        if category and topic.casefold() == category:
            topic = None
        if topic:
            evidence.append("news-topic-after-about-or-on")
    if topic is None and category is None:
        happening_topic = re.search(
            r"\bwhat(?:'s| is) happening\s+in\s+(.+?)(?=[,;.!?]|$)",
            query,
            re.IGNORECASE,
        )
        if happening_topic:
            topic = happening_topic.group(1).strip(" '\"")
            evidence.append("topic-after-happening-in")
    if topic is None and category is None:
        marker = NEWS_MARKER_RE.search(query)
        if marker:
            before_marker = query[: marker.start()].strip(" ,")
            before_marker = re.sub(
                r"^(?:and\s+|the\s+|latest\s+|show\s+me\s+|give\s+me\s+)",
                "",
                before_marker,
                flags=re.IGNORECASE,
            )
            before_marker = re.sub(
                rf"^(?:\d+|{'|'.join(NUMBER_WORDS)})\s+",
                "",
                before_marker,
                flags=re.IGNORECASE,
            )
            if before_marker and not re.search(
                r"\b(?:weather|forecast|tomorrow|today)\b",
                before_marker,
                re.IGNORECASE,
            ):
                tokens = before_marker.split()
                if len(tokens) <= 5 and not any(
                    token.casefold() in NUMBER_WORDS for token in tokens
                ):
                    topic = before_marker
                    evidence.append("topic-before-news-marker")

    if topic:
        operation: NewsOperation = "topic_search"
        category = None
    elif category:
        operation = "category_news"
    else:
        operation = "latest_headlines"
        evidence.append("latest-headlines-default")
    return topic, category, operation, count, evidence


def _extract_news_locale(query: str) -> tuple[str | None, str | None]:
    """Extract explicit locale hints without guessing from unrelated text."""
    language = None
    country = None
    match = re.search(
        r"\b(?:language|in)\s+([A-Za-z]{2}|English|French|German|Spanish|"
        r"Italian|Japanese|Chinese|Russian|Ukrainian)\b",
        query,
        re.I,
    )
    if match:
        code = match.group(1)
        language = {
            "english": "en",
            "french": "fr",
            "german": "de",
            "spanish": "es",
            "italian": "it",
            "japanese": "ja",
            "chinese": "zh",
            "russian": "ru",
            "ukrainian": "uk",
        }.get(code.casefold(), code.lower())
    match = re.search(r"\bcountry\s+([A-Za-z]{2})\b", query, re.I)
    if match:
        country = match.group(1).upper()
    else:
        match = re.search(r"\bin\s+([A-Za-z]{2})\b", query, re.I)
        if match:
            code = match.group(1).upper()
            if code in set(COUNTRY_CODES.values()):
                country = code
    return language, country


def _inherit_weather(target: dict[str, Any], context: Any) -> None:
    """Copy only confirmed weather fields into the inherited parameter set."""
    target.update(_weather_context_values(context))


def _weather_context_values(context: Any) -> dict[str, Any]:
    """Represent the complete confirmed location and prior forecast choice."""
    return {
        "location": context.location_name,
        "latitude": context.latitude,
        "longitude": context.longitude,
        "country_code": context.country_code,
        "country": context.country,
        "admin1": context.admin1,
        "timezone": context.timezone,
        "weather_task_type": context.task_type,
        "forecast_days": context.forecast_days,
    }
