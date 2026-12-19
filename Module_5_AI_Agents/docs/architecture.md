# Architecture

## Specialized agents

The Weather Agent and News Agent are deterministic, rule-based components. They
do not use an LLM or external AI service. Each accepts a typed Pydantic task,
discovers available MCP tools when a connection is needed, invokes only the
required tools, validates their structured results, and returns a shared `AgentResult` containing status,
response, structured data, attribution, warnings, invoked tools, and elapsed
time.

The Weather Agent resolves names with `geocode_location`; an ambiguous result
requires explicit user selection. Previously confirmed coordinates can be
provided to skip geocoding. Forecast dates are interpreted in the timezone
returned by Open-Meteo. The News Agent uses `get_latest_news` for headlines and
categories and `search_news` for topic searches. It presents RSS metadata only
and does not claim that linked article content was read or independently
verified. Article content remains untrusted data.

## Weather recommendation heuristics

The Weather Agent's practical suggestions use configurable defaults:

| Suggestion | Default trigger |
| --- | --- |
| Umbrella or rain protection | Tomorrow's precipitation probability is at least 40%, a rain weather code is present, or current precipitation is positive |
| Warm layers | Tomorrow's minimum temperature, or current apparent temperature when the forecast minimum is unavailable, is at or below 8 °C |
| Wind-resistant outer layer | Current wind speed is at least 35 km/h |
| Slippery-surface caution | Current or tomorrow's WMO code indicates snow or freezing precipitation |

These are educational heuristics, not official weather warnings. Thresholds
can be supplied through `WeatherRecommendationThresholds`. Missing measurements
remain missing and are never interpreted as zero.

## Intent parsing and conversational memory

`IntentParser` uses explicit English phrase, keyword, and pattern rules to
produce a typed `ParsedIntent`. It detects weather, news, combined requests,
greetings, help, unsupported requests, and clarification needs. It extracts
weather task type, location and recognized country codes, forecast duration,
news topic/category, article count, and basic locale hints. A matched-rule list
provides explainable evidence; it is not a statistical confidence score.

The parser recognizes common requests such as “weather in Paris,” “today's
forecast for New York,” “will it rain tomorrow in London,” “a 4-day forecast
for Oslo,” “news about climate change,” “three technology headlines,” and
combined requests such as “weather in Almaty and AI news.” A news topic such
as “weather” remains a news query when expressed as “news about weather.”
English is the supported language; this is not a multilingual parser.

`ConversationMemory` keeps an in-process `ConversationState` per instance.
It stores a configurable bounded list of turn metadata, separate confirmed
weather and news contexts, last task/result metadata, active domain, pending
location clarification, and bounded displayed-news identifiers per query
context. It does not persist data or retain raw external payloads. Successful
results may update their matching domain context; failures, empty results, and
ambiguous resolution do not overwrite confirmed locations or news context.
`reset()` clears turns, contexts, pending clarification, and article history;
independent instances do not share data.

For follow-ups, confirmed weather coordinates and full location metadata are
inherited only when the user has not supplied a replacement location. A new
city inherits a relevant forecast period but never the old coordinates. News
follow-ups can inherit the prior topic/category, language, and country. A
counted continuation such as “five more” is distinguished from an explicit
fresh search.

When WeatherAgent returns actual ambiguous candidates, memory retains the
original weather request, period, and candidate details. Numeric or textual
selection answers are accepted only when they identify exactly one candidate.
Out-of-range or tied choices keep clarification pending. A new explicit
weather/news request cancels stale selection state. A selected location is
preserved with country code, country, administrative region, coordinates, and
timezone so the Supervisor can resume the original task accurately.

Rule-based language understanding is intentionally limited: unusual phrasing,
ambiguous names, unsupported languages, complex negation, and some
conjunction/topic boundaries may require clarification or may be unsupported.

## MCP boundary

Both agents obtain weather and news data exclusively through the existing
stdio-based MCP client. The project-built Open-Meteo-backed MCP server is a
genuine MCP integration, not an official server maintained by Open-Meteo.
The servers remain responsible for external HTTP requests. The news provider
is Google News RSS, an alternative to the assignment's named providers; its
feed notice limits usage to personal, non-commercial feed-reader use, and
mentor approval and permitted educational use remain unresolved. RSS-provided
descriptions are displayed when usable, but article bodies are not retrieved
and summaries are not fabricated; the required news summaries are therefore
only partially fulfilled.

## PPALE lifecycle, Planner, and Supervisor

`PPALELifecycle` composes the existing `IntentParser`, `Planner`,
`ConversationMemory`, and the Supervisor's agent execution callback. It does
not implement a second parser, planner, MCP client, or agent runner.

| Course stage | Existing component and responsibility |
| --- | --- |
| **Perceive** | `IntentParser` detects the English request, explicit and inherited parameters, missing fields, and pending location selections. |
| **Plan** | `Planner` builds typed Weather/News tasks and chooses single-agent, parallel, sequential, or no-execution handling. |
| **Act** | `Supervisor` invokes the existing specialized agents, each of which calls tools only through the MCP client; task timeouts and independent failure handling remain in place. |
| **Learn** | `ConversationMemory` records one turn, updates only validated successful context, and stores IDs for articles included in the final response. This is short-term context adaptation, not model training or weight updates. |
| **Evaluate** | Typed evaluation checks task statuses, completeness, requested/displayed article counts, source attribution, and structured errors. Expected clarification is not treated as an execution failure. |

Before committing context, tasks pass their Pydantic validation, returned
agent results must match their planned task IDs, and weather context is only
stored from a successful/partial-success result with valid coordinates and
location metadata. Ambiguous geocoding candidates stay pending until one
candidate is uniquely matched to an explicit user selection. News articles
are validated by the News Agent; their identifiers are recorded only after
the continuation filter has selected the articles that will be presented.
No independent factual verification of provider data is performed.

`Planner` consumes the typed `ParsedIntent` and creates validated `WeatherTask`
and/or `NewsTask` objects. It keeps weather and news parameters separate,
forwards confirmed weather coordinates and all available location metadata,
and does not create agent work for greetings, help, unsupported requests, or
clarifications without executable parameters. Combined tasks are planned in a
stable Weather-then-News order. They run concurrently by default; a sequential
strategy can be selected for controlled comparisons. A single-agent plan does
not incur orchestration overhead from an unnecessary second task.

`Supervisor.execute()` accepts a natural-language query and either uses its
own isolated in-memory session or a caller-provided `ConversationMemory`.
It delegates the five stages to `PPALELifecycle`; Act calls the existing
bounded Supervisor runner. Agent exceptions and timeouts become safe
per-task errors; one domain's failure does not cancel the other domain.
Parallel results are collected in plan order, not completion order. The
Supervisor preserves each final `AgentResult`, actual invoked MCP tool names,
source attribution, warnings, timing, and a typed trace of stage and task
outcomes.

The aggregate status is `success` when all requested work succeeds,
`partial_success` when useful data is available but another requested part
failed, returned no results, was incomplete, or needs clarification,
`clarification_required` when no useful result can be returned until the user
clarifies, `no_results` when every executed agent reports no results, and
`error` when all useful execution fails. Greetings, help, and unsupported
requests return a `conversational` status without calling an agent. Structured
clarification includes missing parameters and validated location candidates.
Candidate selection is passed back through the parser and replans only the
resumable task; already completed work in another domain is not repeated.

One user query creates one memory turn. If multiple agents contribute, that
turn stores safe metadata for each result, while weather and news contexts
remain independent. Failed results do not replace successful domain context.
The Supervisor and default memory instance are per object; callers serving
multiple users should pass a distinct `ConversationMemory` per session. There
is no global shared conversation state or persistent storage.

### Context-based news deduplication

For a continuation, the Planner asks the existing News MCP tool for up to 20
candidate articles (the tool's current maximum). `PPALELifecycle` compares
their stable article URLs with the bounded identifier history for the same
topic, category, language, and country, then returns at most the requested
number of unseen articles. URL normalization trims whitespace, lowercases the
scheme, and drops only the fragment; redirect URL path and query parameters
are preserved. The filter also avoids duplicate identifiers within one
candidate batch.

Only IDs of selected articles are recorded after result validation and before
final rendering. The per-session memory defaults to at most 20 news contexts
and 200 IDs per context; both limits are configurable and reset with the
conversation. An explicit fresh search does not exclude prior IDs, but its
displayed IDs are retained for a later continuation. If fewer unseen
candidates are returned than requested, the result is `partial_success` with
the requested, retrieved, excluded, and displayed counts. If none remain, the
result is `no_results`; previously displayed articles are never presented as
new. There are no extra retrieval retries. URL-based identity cannot detect
semantic duplicates about the same event published at different URLs.

### Request flow

```mermaid
flowchart TD
    U[User query] --> S[Supervisor + PPALELifecycle]
    S --> P[Perceive: IntentParser + context]
    P --> M[ConversationMemory]
    M --> P
    P -->|ParsedIntent| PL[Plan: existing Planner]
    PL --> A[Act: existing Supervisor runner]
    A -->|parallel or sequential| W[WeatherAgent]
    A -->|parallel or sequential| N[NewsAgent]
    W --> MC[MCP client]
    N --> MC
    MC --> WM[Open-Meteo MCP server]
    MC --> NM[Google News MCP server]
    WM --> W
    NM --> N
    W --> L[Learn: validate, deduplicate, update memory]
    N --> L
    L --> M
    L --> E[Evaluate: completeness and status]
    E --> R[SupervisorResult + execution trace]
    R --> U
```

The assignment explicitly allows a custom orchestrator. The Supervisor is
that orchestrator; an LLM, LangChain, or LlamaIndex is not required.

`ExecutionTrace` records actual Perceive, Plan, Act, Learn, and Evaluate events
with UTC timestamps, measured durations, outcomes, related task IDs, and
concise stage details. Task events include actual statuses and tool names;
Learn events include context changes and continuation exclusion counts;
Evaluate events include article counts, completion, attribution gaps, and
whether a structured error occurred. A stage skipped for a clarification or
unsupported request is recorded as skipped rather than described as executed.
The Streamlit technical-details view displays these request-level observations.

The agents remain deterministic, rule-based programs; the lifecycle does not
add LLM reasoning, model training, autonomous weight updates, advanced
reflection loops, multi-layer retry strategies, or persistent storage.
English phrasing and provider freshness/metadata limitations still apply.

## Reflection, errors, and recovery

`ReflectionEngine` inspects the actual typed `AgentResult`, planned domain,
required structured fields, source attribution, and recorded tool attempts.
It emits a `ReflectionAssessment` for each task. The assessment accepts a
complete success, preserves partial data, requests clarification, returns
legitimate no-results outcomes, recommends a retry for an eligible transient
operation, or stops on permanent failure/exhaustion. An agent's success status
with missing required fields is evaluated as incomplete. Reflection does not
verify provider facts independently and does not produce hidden reasoning or
chain-of-thought.

The shared error classifier maps provider and agent codes to:

| Category | Typical handling |
| --- | --- |
| Invalid input or missing parameters | Explain the safe validation issue or ask the user; no retry |
| Ambiguous location or location not found | Ask for a unique location or return no results; no retry |
| No news results | Return the empty result accurately; no retry |
| Network connection failure, timeout, rate limit, temporary upstream failure | Retry the failing MCP operation once if the deadline permits |
| Malformed provider response | Stop and return a structured safe error; no retry |
| MCP protocol/tool failure or unexpected internal error | Stop, preserve independent successful results, and log a concise diagnostic |

The effective retry limit is **two provider attempts total per eligible MCP
tool operation** (the initial attempt plus one recovery). `MCPClient` owns this
retry; it does not rerun an entire agent or repeat a successful sibling task.
The News MCP server now makes one HTTP request per tool invocation so its
previous inner retry loop cannot multiply the client's budget. Weather MCP
also makes one provider request per tool invocation. MCP session initialization
and tool discovery have a separate, at-most-one transport recovery; these do
not make provider requests. A surfaced `Retry-After` value is honored only
when the wait fits the active deadline; otherwise the operation stops without
sleeping past its budget. Invalid input, clarification, empty results,
malformed data, and permanent errors are not retried.
These fallback mechanisms do not automatically switch to another provider.

The Supervisor defaults to a 30-second per-agent deadline and a 60-second
overall request deadline. A sequential second task receives only the
remaining overall time; parallel tasks retain independent per-task limits.
Backoff is asynchronous and bounded. These limits are configurable through
the Supervisor and MCP client constructors. A request cancelled at its deadline
is traced as interrupted or timed out; useful independent results are retained.

Overall results distinguish success, partial success, clarification required,
no results, and failure. For example, a successful News result remains
available when Weather fails or needs location clarification. Expected
clarification is not a system failure. User-facing errors use safe messages
and structured categories; they omit stack traces, credentials, and raw
provider payloads.

## Provider-result caching

`InMemoryToolCache` stores deep-copied, schema-validated provider responses
in a bounded 512-entry in-process cache. A Supervisor shares one injected
cache across its default Weather and News agents; separately constructed
agents/Supervisors can use separate cache instances. Cache keys include the
MCP server, operation, and normalized arguments. Weather keys therefore
include latitude, longitude, timezone, and forecast duration; the requested
weather fields are fixed by the current MCP tool contract. News keys include
the operation, topic/category, language, country, and candidate count.
Geocoding keys include normalized place and country code.

Default engineering TTLs are:

| Result | Default TTL |
| --- | --- |
| Geocoding | 24 hours |
| Weather | 5 minutes |
| News candidates | 2 minutes |

These are engineering defaults, not guarantees of provider freshness. Provider
`retrieved_at` timestamps are retained unchanged; traces separately report
cache age and expiry. Expired entries are removed and treated as misses; stale
data is never silently served as current. Only matched geocoding, complete
weather, and non-empty successful news responses are eligible. Errors,
ambiguous or unresolved locations, not-found geocoding, malformed results, and
empty news feeds are not cached. Conversation-dependent final responses are
never cached.

Continuation deduplication runs after either a cached or fresh candidate
response, so a cache hit cannot cause already displayed URLs to be shown as
new. Explicit “refresh” requests bypass the corresponding result cache; the
UI provides a separate cache-clear control. Callers can also inject a cache
with a controlled lifetime. Cache hits are represented as cache events, not MCP tool
invocations. Tool discovery may still initialize the local MCP process, but
the cached provider operation itself is not called or counted.

## Trace event detail

Each `ExecutionTrace` has request, conversation, and plan identifiers and
retains at most 256 newest events by default. Events distinguish PPALE stage,
task, individual MCP tool invocation, cache access, recovery, and reflection.
They include task/agent/tool identifiers, UTC timestamp, measured duration,
outcome, attempt, cache hit/miss/expiry/bypass, cache age and original
retrieval time, error category, recovery decision, and concise details. Raw
provider payloads are not placed in the trace. Parallel task durations remain
individual measurements; they are not summed as sequential elapsed time.
Trace context is propagated with context variables so concurrent tasks remain
associated with the correct request and session.

MCP server diagnostics use stderr only. Log messages are concise and omit
Google News query URLs and article content; stdio stdout remains reserved for
the MCP protocol.

### Transient recovery sequence

```mermaid
sequenceDiagram
    participant S as Supervisor / PPALE Act
    participant A as Specialized Agent
    participant C as MCPClient
    participant M as MCP server
    participant P as External provider
    S->>A: Execute typed task within task/request deadline
    A->>C: Call one MCP tool operation
    C->>M: Tool attempt 1
    M->>P: Single provider request
    P-->>M: Transient error (for example 503 or timeout)
    M-->>C: Structured error or MCP tool error
    C->>C: Classify; check one-retry budget and deadline
    C->>M: Tool attempt 2 (only if eligible and deadline allows)
    M->>P: Single provider request
    P-->>M: Valid response or final error
    M-->>C: Structured result
    C-->>A: Return actual final operation result
    A-->>S: Typed AgentResult (no whole-agent rerun)
    S->>S: Reflect, preserve peers, update memory once, evaluate
```

### Reported timing baseline

Earlier independent terminal measurements were: Weather Agent 3.482 seconds,
News Agent 4.152 seconds, and a combined parallel Supervisor request 4.433
seconds. These are separate observations; the two individual durations must
not be added or presented as a measured sequential benchmark. An earlier
“five more” request repeated all five displayed articles; the current
identifier-based continuation filter excludes retained URL identifiers.

## Streamlit application

`app.py` is the presentation entry point. It delegates requests to one
`Supervisor` stored in the browser's `st.session_state`; that Supervisor owns
the session's `ConversationMemory` and bounded `InMemoryToolCache`. No global
mutable conversation state is shared between browser sessions. Conversation
reset clears chat, memory, deduplication history, and session counters but
retains the Supervisor and provider cache. Clearing the data cache is a
separate control; starting a new independent session creates a new Supervisor,
memory, and cache.

The UI renders structured `AgentResult` fields and actual PPALE trace events.
It does not redo parsing, planning, agent selection, retries, reflection, news
deduplication, or evaluation. Weather cards distinguish observations and
forecasts, preserve missing measurements as unavailable, show Open-Meteo
attribution, and label recommendations as heuristics. News cards show available
RSS metadata, validate HTTP(S) links, render external text as plain text, and
state that article bodies are not read or independently verified. Location
selection controls pass an explicit candidate number back through
`Supervisor.execute()`, so the backend resumes its pending task; successful
results from other domains are not resubmitted.

### Streamlit session and async request lifecycle

Every request is run synchronously from Streamlit using `asyncio.run()` around
the existing asynchronous `Supervisor.execute()` call. This creates and closes
a fresh event loop per submitted request. No event-loop or MCP session object
is stored in session state. The MCP client owns its stdio subprocess inside an
async context manager and clears its active session when that context exits.
The agents create an MCP client for each operation. When a connection is
needed, its subprocess and protocol session are closed at the end of the
operation; a valid news-cache hit does not create one. The bounded in-memory
cache and conversation state remain on the session's Supervisor object across
reruns.

Chat submissions receive a unique submission identifier before execution.
Identifiers are retained in a bounded session list to prevent the same queued
widget submission from executing twice. Only completed outcomes and measured
wall-clock durations update the session counters. Average request duration
uses the measured UI wall time; per-agent durations remain separate and are
never summed to approximate elapsed time. The PPALE `Learn` stage is shown as
short-term memory adaptation, not model training.

### Lifecycle, trace, and session observability

Each assistant response displays the five stages using actual
`event_type="stage"` records and their measured durations, outcomes, and
messages. Technical details are collapsed by default and separate lifecycle,
task, and tool-level events. They show planned task IDs/domains, actual agent
statuses and durations, provider tool invocations, cache events, recovery
attempts, attribution, request identifiers, evaluation, and total measured
wall-clock time. Cache hits are shown as cache events and are not represented
as provider tool invocations. Parallel agent durations are not combined.
Provider text is not interpreted as progress, and no chain-of-thought is
displayed.

The sidebar exposes the Planner's existing parallel or sequential strategy
setting, actual TTL defaults (24 hours for geocoding, 5 minutes for weather,
and 2 minutes for news), cache size and observed hit/miss counts, conversation
controls, and session statistics. Agent service status is described as
unverified until a successful operation has actually occurred in that session;
the interface does not claim an independent provider health check.

### Cache-hit latency investigation

An instrumented live news request showed that the previous cache-hit path took
2.806 seconds, including 2.539 seconds inside MCP session initialization;
the cache lookup itself took approximately 0.0001 seconds. Initialization
includes waiting for the new server process to start and respond, not just
protocol-handshake work. The tool round trip on a miss includes IPC and server
processing as well as the external provider request; it is not an isolated
provider-network measurement.

The News Agent now checks for an unexpired, previously validated cached result
before opening a process. A hit is revalidated by the agent, emits the normal
cache trace, and skips MCP startup and discovery. A miss, expired entry, or
explicit refresh follows the original discovery, timeout and retry path.
In one subsequent live measurement, the equivalent news hit took 0.006 seconds;
this is an illustrative single comparison, not a benchmark distribution.
Weather cache hits still open an MCP session. Cached news can be used without
rechecking the current server's tool list until the entry expires or is
refreshed. See `experiments/README.md` for measured conditions and limitations.

The interface uses installed Streamlit components and no additional
dependencies, external fonts, custom frontend code, or unsafe HTML rendering.
Launch locally with `.\.venv\Scripts\python.exe -m streamlit run app.py`.
