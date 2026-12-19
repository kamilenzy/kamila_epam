# Technical Report: Multi-Agent Weather & News Assistant

**Author:** Kamila Orynbekova  
**Project:** Module 5 — AI Agents, EPAM TechOrda training

## 1. Executive Summary

The application combines a Streamlit chat interface, a custom Supervisor, two
specialized deterministic agents, session-local memory and two project-built
MCP servers. Open-Meteo supplies geocoding and weather; Google News RSS
supplies news metadata. No API key, paid service or LLM is required by the
current implementation. Perceive, Plan, Act, Learn and Evaluate (PPALE)
compose an observable request lifecycle. Learning means adapting future
requests using validated short-term state, not changing model weights.

The independently reported baseline was **201 tests passed in 22.09 seconds**
with `pip check` reporting no broken requirements. Saved paired trials measured
mean parallel/sequential wall times of 0.0631/0.1093 seconds offline and
4.7471/7.9184 seconds live. The 70-query, manually authored intent set
produced 97.14% intent accuracy and 100% routing accuracy. These are limited
observations, not population estimates. Google News RSS suitability and mentor
approval remain unresolved. The mandatory public screencast URL is pending.

## 2. Problem Statement and Objectives

The project aims to answer weather and news questions in one interface,
including combined questions and context-dependent follow-ups. The engineering
objectives are separation of specialized responsibilities, typed tool
integration, explainable routing, bounded recovery, explicit clarification,
source attribution and measurable execution. The solution uses low-resource,
rule-based components rather than an LLM or framework-based agent runtime.

## 3. Requirements and Acceptance Criteria

The following matrix uses the official requirements supplied for this
assignment. **Implemented** describes the verified design and tests, not a
guarantee of provider availability; **partial**, **deviation** and **pending**
identify remaining gaps.

### Official success criteria

| Criterion | Source and test evidence | Status |
|---|---|---|
| 1. Answer weather questions with current Open-Meteo data | [Weather MCP server](mcp_servers/weather_server.py), [Weather Agent](agents/weather_agent.py), [server tests](tests/test_weather_server.py), [live smoke](tests/live_ppale_smoke.py) | Implemented: current data and forecasts through a custom Open-Meteo-backed MCP server; live data depends on connectivity. |
| 2. Provide latest news from the chosen source | [News MCP server](mcp_servers/news_server.py), [News Agent](agents/news_agent.py), [server tests](tests/test_news_server.py), [live smoke](tests/live_ppale_smoke.py) | Deviation: latest and topic news use Google News RSS rather than a named provider; approval and permitted use are unresolved. |
| 3. Route queries through agent orchestration | [Supervisor](agents/supervisor.py), [planner](core/planner.py), [routing tests](tests/test_supervisor.py) | Implemented: weather, news and combined requests. A custom orchestrator is explicitly allowed. |
| 4. Run as a Streamlit application | [app.py](app.py), [UI rendering](ui/render.py), [UI tests](tests/test_ui.py) | Implemented; the interface has also been manually launched. |
| 5. Handle edge cases and errors gracefully | [reflection](core/reflection.py), [MCP client](utils/mcp_client.py), [Supervisor tests](tests/test_supervisor.py), [fault results](experiments/results/faults_offline.json) | Implemented with bounded retries, structured errors, clarification and preserved independent results; no automatic provider switching. |
| 6. Work without API keys | [MCP configuration](mcp_config/servers.json), [weather server](mcp_servers/weather_server.py), [news server](mcp_servers/news_server.py), [provider decision](docs/news_provider_decision.md) | Implemented using key-free endpoints, subject to the news-provider deviation and provider terms. |

### Other mandatory implementation and submission requirements

| Requirement | Source and test evidence | Status |
|---|---|---|
| Python 3.10+ and Streamlit | [requirements](requirements.txt), [UI tests](tests/test_ui.py), [recorded environment](experiments/results/environment.json) | Assignment minimum is 3.10+; Python 3.12.10 is verified. Other Python versions are untested. |
| MCP integration, including Open-Meteo current weather and forecasts | [MCP client](utils/mcp_client.py), [weather server](mcp_servers/weather_server.py), [stdio tests](tests/test_mcp_client.py) | Implemented with a genuine custom MCP server backed by Open-Meteo, not a provider-maintained official server. |
| TheNewsAPI, GNews or NewsAPI without API keys | [Provider decision](docs/news_provider_decision.md), [news server](mcp_servers/news_server.py) | Deviation requiring approval: the named services document credential requirements; the key-free alternative is Google News RSS, whose permitted use is unresolved. |
| Latest headlines, topic searches and formatted summaries | [news server](mcp_servers/news_server.py), [rendering](ui/render.py), [news tests](tests/test_news_server.py) | Partial: headlines and topic searches work; usable RSS descriptions are shown when available. Article bodies are not fetched and summaries are not fabricated. |
| Natural-language weather/news/combined parsing, routing and response aggregation | [parser](core/intent_parser.py), [planner](core/planner.py), [Supervisor](agents/supervisor.py), [parser tests](tests/test_intent_parser.py), [routing tests](tests/test_supervisor.py) | Implemented using deterministic English rules; recognition is not unrestricted. |
| Multi-turn context, follow-ups and chat history | [memory](core/memory.py), [UI session](ui/session.py), [memory tests](tests/test_memory.py), [memory evaluation](experiments/results/memory_offline.json) | Implemented in session-local memory; not durable storage. |
| Connectivity errors and fallback mechanisms | [MCP client](utils/mcp_client.py), [reflection](core/reflection.py), [reflection tests](tests/test_reflection.py), [fault results](experiments/results/faults_offline.json) | Implemented through bounded retries, safe structured errors and preservation of independent successful results; no alternative-provider failover. |
| Natural-language Streamlit input, weather display, headlines and conversation history | [app.py](app.py), [UI rendering](ui/render.py), [UI tests](tests/test_ui.py) | Implemented, with the summary limitation above. |
| Complete source, configuration and pinned requirements | [source layout](README.md#project-layout), [MCP configuration](mcp_config/servers.json), [requirements](requirements.txt) | Present; verify final inclusion when packaging. |
| README setup, usage and architecture | [README](README.md) | Present. |
| Public screencast URL in `video_link.txt` | [video placeholder](video_link.txt) | **Pending mandatory deliverable:** record a screencast and supply a publicly accessible URL. |
| ZIP name and submission | This assignment specifies `Module Name_PT1_[YourFirstName]_[YourLastName].zip`, one submission attempt and a 100-point maximum. | **Pending:** prepare the correctly named ZIP and submit only after approval and final checks. |

PPALE, selectable parallel/sequential execution, tracing, reflection, bounded
cache and URL-based news deduplication are additional engineering
enhancements. They are not represented as mandatory official criteria.

## 4. Technology Stack and Environment

The saved environment records Windows 10 build 19045, Python 3.12.10 and an
Intel64 Family 6 Model 142 Stepping 12 processor. The assignment requires
Python 3.10+; Python 3.12.10 is verified, while other versions are untested.
Direct dependencies in [requirements.txt](requirements.txt) are Streamlit
1.68.0, MCP Python SDK 2.3.0, HTTPX 0.29.0, Pydantic 2.14.4, feedparser
6.0.14, AnyIO 4.16.0, pytest 9.2.0 and pytest-asyncio 1.5.0. AnyIO is imported
directly by the MCP client. The application cache uses standard-library
`OrderedDict`, locking and clocks.

## 5. System Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI and session state]
    UI --> S[Supervisor]
    S --> L[PPALE lifecycle]
    L --> IP[Intent Parser]
    L --> PL[Planner]
    L <--> M[Conversation Memory]
    L --> R[Reflection and evaluation]
    L --> T[Execution Trace]
    S --> W[Weather Agent]
    S --> N[News Agent]
    W --> C[MCP client and cache]
    N --> C
    C -->|stdio protocol| WS[Custom Weather MCP server]
    C -->|stdio protocol| NS[Custom News MCP server]
    WS -->|HTTPS| OM[Open-Meteo geocoding and forecast]
    NS -->|HTTPS| GN[Google News RSS]
    R --> UI
    T --> UI
```

The presentation layer stores one Supervisor per Streamlit session. The
Supervisor delegates lifecycle work to `PPALELifecycle`, routing to agents
through its task runner. The MCP client owns local stdio transport and
session management; the custom servers expose tools and perform external
HTTP requests. The cache stores validated provider results, not final
conversation-dependent answers. `ExecutionTrace` records observed lifecycle,
task, tool, cache, reflection and recovery events.

## 6. Agent Design and Course Concept Mapping

| Concept | Actual implementation | Limitation |
|---|---|---|
| Specialized agents | `WeatherAgent` and `NewsAgent` implement `BaseAgent` and return `AgentResult`. | Rules and validation, not autonomous LLM agents. |
| Multi-agent orchestration | `Supervisor` runs typed planned tasks and aggregates results. | Only two fixed domains. |
| Perception | `IntentParser.parse` extracts English intent, parameters and context. | Lexical patterns can miss paraphrases or ambiguity. |
| Planning | `Planner.plan` constructs `WeatherTask` and/or `NewsTask`. | Deterministic decomposition, not open-ended planning. |
| Action and tools | Agents invoke discovered MCP tools via `MCPClient`. | Provider availability and tool contracts constrain results. |
| Learning and memory | `ConversationMemory` updates successful context and article identifiers. | In-process session adaptation only; no weight updates or reinforcement learning. |
| Evaluation | `PPALELifecycle` checks completion, counts, attribution and errors. | Does not fact-check external data. |
| Parallel planning/execution | Independent combined tasks can run using `asyncio.gather`. | Task durations must not be added as sequential wall time. |
| Reflection and recovery | `ReflectionEngine` assesses results; the MCP client retries eligible operations. | Fixed rules and bounded retry, not free-form reasoning. |
| Observability | Typed trace events and a Streamlit technical-details view. | Events are bounded and capture recorded operations, not hidden reasoning. |

## 7. Model Context Protocol Integration

`mcp_config/servers.json` selects `${PYTHON}` — resolved to the running
interpreter — and launches the two project modules with stdio. On a
connection, `MCPClient.connect()` starts a subprocess, initializes a
`ClientSession` and manages it with async context managers. Agents discover
tools, invoke the required operation, validate structured responses and
release the session. A valid cached News Agent result can bypass connection
and discovery; weather cache hits still open a session.

| Project-built MCP server | Tool and parameters | Result |
|---|---|---|
| Weather | `geocode_location(name, country_code=None)`; name 2–100 characters, optional two-letter country code | Matched, ambiguous or not-found candidates, up to 10 requested from Open-Meteo. |
| Weather | `get_weather(latitude, longitude, timezone="auto", forecast_days=2)`; days 2–16 | Current conditions and daily forecast including temperature and maximum precipitation probability. |
| News | `get_latest_news(limit=5, language="en", country="US", category=None)` | Recent headline/category metadata; limit 1–20. |
| News | `search_news(topic, limit=5, language="en", country="US")` | Recent topic-search metadata; topic 1–100 characters and limit 1–20. |

Coordinates, locale codes and response fields are validated. The weather
server attributes Open-Meteo; the news server identifies Google News RSS.
Failures are surfaced as MCP or structured provider errors and classified by
the client/agent. These are custom integrations backed by providers, **not
provider-maintained official MCP servers**. MCP background and SDK references
are [1] and [2].

## 8. Data Source Selection

Open-Meteo provides key-free weather and geocoding endpoints suitable for this
prototype [3, 4], subject to provider terms and availability. Project
documentation identifies TheNewsAPI, GNews and NewsAPI as named alternatives;
their official documentation requires account-issued tokens or API keys
[5–7]. That conflicts with the key-free objective.

Google News RSS was selected as a key-free educational alternative. It is not
a guaranteed public developer API. Its feed notice limits usage to personal,
non-commercial feed-reader use, and broader use or distribution requires
careful confirmation. The project's [provider decision](docs/news_provider_decision.md)
records point-in-time feed observations, restrictions and the outstanding
mentor approval. No approval is claimed here.

## 9. Intent Recognition and Planning

`IntentParser` emits `ParsedIntent` with a weather, news, both, clarification,
greeting, help or unsupported intent. It extracts explicit location, forecast,
topic/category, count and locale fields, and can inherit matching session
context. Its matched rules are explanations, not calibrated probabilities.
`Planner` makes validated, domain-specific tasks; no task is planned when
greeting, help or unsupported input requires no agent. One task uses
`single_agent`; two independent tasks use the selected parallel or sequential
strategy. Missing location may lead to clarification while executable news is
still preserved.

```mermaid
sequenceDiagram
    actor U as User
    participant UI as Streamlit
    participant L as Supervisor and PPALE
    participant P as Parser and Planner
    participant W as Weather Agent
    participant N as News Agent
    participant M as MCP servers
    U->>UI: Combined weather and news query
    UI->>L: One submitted request
    L->>P: Perceive and build typed tasks
    par Parallel strategy
        L->>W: Weather task
        W->>M: Weather MCP tools
        M-->>W: Structured weather data
    and
        L->>N: News task
        N->>M: News MCP tool
        M-->>N: Structured RSS metadata
    end
    W-->>L: Weather result or clarification
    N-->>L: News result or error
    L->>L: Learn, reflect and evaluate
    L-->>UI: Results and observed trace
    UI-->>U: Render results and any clarification
```

With the sequential strategy, the task runner awaits each planned task in
order instead of the `par` block; the same result and deadline contracts apply.

## 10. PPALE Lifecycle

```mermaid
flowchart LR
    P[Perceive: parse and resolve context] --> PL[Plan: typed tasks]
    PL --> A[Act: run tasks or record skipped]
    A --> L[Learn: validate and update session state]
    L --> E[Evaluate: reflect and aggregate outcome]
```

1. **Perceive:** recognizes request and context, including a unique pending
   candidate selection and missing information.
2. **Plan:** produces tasks and strategy or an appropriate conversational or
   clarification response.
3. **Act:** invokes the Supervisor runner. A stage can be skipped if there are
   no executable tasks, or interrupted by deadlines.
4. **Learn:** records one turn, filters continuation results and updates
   eligible domain context. Location is confirmed only from valid successful
   results or a unique explicit candidate choice.
5. **Evaluate:** checks completion, attribution, counts and structured errors
   and returns success, partial success, clarification, no results, error or
   conversational status. Expected clarification is not a system failure.

The stage trace records outcomes, not fabricated intermediate reasoning.
Learn precedes Evaluate; relevant validation occurs before state updates.

## 11. Conversation Memory

`ConversationMemory` owns a typed state per instance. Defaults include 20
recent turn records, 20 news contexts and 200 displayed identifiers per
context. Successful weather results retain coordinates, country, region and
timezone when available; news context retains topic/category, count,
language and country. Failed and unresolved results do not replace confirmed
locations. A new city does not inherit old coordinates. The UI holds its own
message/result history in addition to this bounded memory.

For example, `Weather in Almaty` may return several candidates. The user
selects one; a later `And tomorrow?` can inherit its confirmed coordinates.
For a combined request, news already returned is not repeated when the
pending weather task resumes.

```mermaid
sequenceDiagram
    actor U as User
    participant S as Supervisor
    participant W as Weather Agent
    participant M as Conversation Memory
    U->>S: Weather in Almaty tomorrow
    S->>W: Weather task
    W-->>S: Ambiguous candidates
    S->>M: Store pending request and candidates
    S-->>U: Ask for an explicit choice
    U->>S: Candidate 1
    S->>M: Resolve unique selection
    S->>W: Resume weather task with confirmed coordinates
    W-->>S: Forecast or structured error
    S-->>U: Weather outcome
```

Reset clears conversational context and displayed-article history; UI reset
also clears chat and counters but retains the provider cache. A new
independent session replaces the Supervisor and cache. No durable storage is
implemented.

## 12. News Deduplication

For an explicit continuation, the Planner requests up to 20 candidates. The
lifecycle compares normalized URL identifiers against bounded history for the
same topic/category and locale, excludes prior and in-batch duplicates, and
returns up to the requested count. Normalization preserves Google News
redirect paths and query parameters while removing fragments and normalizing
the scheme. IDs selected for the final response are recorded before UI
rendering. If fewer candidates remain, the result reports partial success;
zero unseen candidates produces no results. An explicit fresh search is not
silently treated as a continuation.

Different URLs reporting the same event are not necessarily duplicates by
this method. Feed order and availability can change; uniqueness is scoped to
retained bounded history.

## 13. Reflection, Reliability and Fault Tolerance

`ReflectionEngine` evaluates typed status, required fields and attribution,
classifies failures and records a recovery assessment. Actual operation-level
retry belongs to `MCPClient`: at most one retry after the first attempt for an
eligible transient failure when deadlines and backoff permit. Initialization
and tool-discovery recovery are separately bounded. An HTTP `Retry-After`
hint is respected only when it fits the remaining deadline. The default
Supervisor limits are 30 seconds per task and 60 seconds per request;
provider HTTP timeouts are 10 seconds for weather and 12 seconds for news.

| Observed class | Recovery | Result |
|---|---|---|
| Transient network, timeout, rate limit or temporary upstream error | Retry the affected operation once if permitted. | Success or explicit final error; no whole-agent replay. |
| Invalid input, ambiguity, no results or malformed data | Do not retry as a transient operation. | Clarification, no results or structured error. |
| Retry exhaustion or permanent failure | Stop retrying. | Preserve any independent successful result. |

```mermaid
flowchart TD
    A[MCP tool attempt] --> B{Outcome}
    B -->|Success| C[Validate and return]
    B -->|Transient| D{Retry budget and deadline permit}
    D -->|Yes| E[Retry same operation once]
    E --> F[Return actual success or final error]
    D -->|No| G[Stop and record recovery decision]
    B -->|Permanent or malformed| G
    G --> H[Preserve independent successful results]
```

The fault experiments below inject errors into an in-process session; they
are not evidence of real provider outages.

## 14. Caching and Performance Optimization

`InMemoryToolCache` stores deep copies in a locked, 512-entry bounded cache.
Keys contain server, tool and normalized arguments. Default TTLs are
**24 hours for geocoding**, **5 minutes for weather**, and **2 minutes for
news**. Only eligible validated provider results are stored. Expiration uses
a monotonic clock, explicit refresh bypasses the relevant entry, and traces
retain cache age, expiry and original provider retrieval time.

```mermaid
flowchart TD
    Q[News task] --> K{Valid unexpired cached result and no refresh}
    K -->|Yes| H[Return cached result and record hit]
    K -->|No| C[Start MCP process and discover tool]
    C --> L[Lookup or bypass cache]
    L -->|Hit| H
    L -->|Miss, expired or bypassed| P[Invoke provider through MCP]
    P --> V{Validated eligible result}
    V -->|Yes| S[Store with TTL and return]
    V -->|No| E[Return structured outcome without caching]
```

For news, a single live pre-optimization cache hit took **2.806 s**, including
**2.539 s** in MCP session initialization; a post-optimization hit took
**0.006 s**. Both recorded zero MCP tool calls. The initialization interval
includes waiting for the server process to become ready. These are single
before/after observations, not statistically established averages. The MCP
tool round trip includes IPC and server work; external network time and
response aggregation were not independently measured. Weather cache hits
still initialize MCP.

![Single live news cache-hit observations](docs/figures/news_cache_profile.svg)

## 15. Streamlit User Interface

The interface offers categorized Weather, News and Combined examples; chat;
weather metrics and forecast tables; source-attributed news cards; numbered
location selection; strategy and technical-detail controls; cache and reset
controls; PPALE stages; and session statistics. External news text is rendered
as text and links are checked before display. Recommendations are labeled
educational heuristics.

`ui/session.py` runs each asynchronous `Supervisor.execute` call through
`asyncio.run`, creating a fresh event loop per request. Session state retains
the Supervisor, cache, messages and bounded submission IDs; it does not retain
the MCP session or event loop. The UI rejects duplicate retained submission IDs,
but this is bounded in-session protection rather than durable exactly-once
delivery.

`tests/test_ui.py` uses Streamlit AppTest and mocked results. Browser checks
and visual review are manual observations, not automated test coverage.
Comprehensive manual validation of both light
and dark themes has not been performed.

## 16. Testing Methodology

Unit and regression tests cover parsing, planning, agents, memory,
deduplication, reflection, cache, trace, UI and experiment conditions.
Local integration tests exercise real MCP stdio servers with local mocked
HTTP providers; offline experiment sessions replace MCP transport/provider
calls in process. Optional live smoke scripts exercise real servers and
external providers. A mock tool event is not a real MCP transport or provider
call.

An independent run recorded **201 passed in 22.09 seconds**; a separate
documentation verification recorded **201 passed in 24.36 seconds**, with
`pip check` reporting **No broken requirements found**. A clean Python 3.12.10
environment installed the final direct pins, passed
`pip check` and imported application modules. Its full test rerun without
competing workloads recorded **201 passed in 12.31 seconds**. An initial run
alongside the live smoke and other checks had **200 passed, one failed**:
a Streamlit AppTest exceeded its three-second timeout. The later pass does
not prove the test cannot time out under load. A live PPALE smoke passed:
weather clarification and follow-up succeeded; five initial and five unseen
news items had zero URL overlap; a combined request preserved news while
weather needed clarification. The temporary Streamlit health endpoint returned
HTTP 200 and `ok`. Actual weather and news MCP launches used the temporary
environment's interpreter and discovered their tools. These observations are
point-in-time checks. No
code-coverage percentage was measured; no claim of complete coverage is made.

## 17. Experimental Evaluation

The saved [CSV and JSON files](experiments/results/) are the primary evidence;
[experiment documentation](experiments/README.md) contains dataset definitions,
formulas and reproduction conditions. Offline and live measurements remain
separate.

### 17.1 Parallel vs. Sequential Execution

**Objective and method:** Compare the same combined request from equivalent
confirmed Almaty context with fresh independent caches. Ten offline pairs use
40 ms scripted tool delays; two live pairs use real MCP/provider calls. Order
alternates within pairs. Wall time and individual agent times are measured.

| Condition | Pairs | Parallel mean (s) | Sequential mean (s) | Mean paired speedup | Mean paired reduction |
|---|---:|---:|---:|---:|---:|
| Offline mocked | 10 | 0.06312757 | 0.10926797 | 1.74029× | 42.1033% |
| Live providers | 2 | 4.74711920 | 7.91839960 | 1.67471× | 40.0287% |

All 20 offline and four live requests succeeded, with two observed tool
attempts per request. Each paired speedup is measured sequential wall time
divided by measured parallel wall time; the mean of paired speedups is not the
ratio of the two aggregate means. Small samples and local scheduling/provider
conditions limit generalization.

![Offline paired execution means](docs/figures/parallel_offline.svg)

![Live paired execution means](docs/figures/parallel_live.svg)

### 17.2 Cache Effectiveness

**Objective and method:** Compare one miss, equivalent hit, explicit refresh
and expiry with scripted data and separately with live news. Expiration uses
an injected clock advanced by 121 seconds, not a real wait. The saved
measurements show:

| Condition | Offline wall time (s) | Live wall time (s) | Tool attempts |
|---|---:|---:|---:|
| Miss | 0.0264 | 4.0702 | 1 |
| Hit | 0.0124 | 0.0042 | 0 |
| Refresh | 0.0364 | 4.3499 | 1 |
| Expired | 0.0315 | 3.8832 | 1 |

All conditions succeeded; displayed identifiers matched the initial result.
Offline metadata also matched; retrieval timestamps were retained and changed
for fresh calls. A hit avoids the provider operation, but timings are
individual samples and the live cache age used the controlled clock. The
older live event format does not distinguish a completed cache store using a
separate outcome field.

### 17.3 Intent Recognition and Routing

**Objective and method:** Measure predicted intent and planned route for a
frozen, manually authored 70-query English set, including explicit contextual
presets. The parser was not modified using these evaluation outcomes.
Accuracy = correct/total; precision = TP/(TP+FP), recall = TP/(TP+FN), F1 =
2PR/(P+R), and macro-F1 is the unweighted class mean.

**Results:** 68/70 intent labels correct (**97.14%**), 70/70 routing labels
correct (**100%**), macro-F1 **0.9413**.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| both | 1.000 | 1.000 | 1.000 | 7 |
| clarification | 1.000 | 1.000 | 1.000 | 4 |
| greeting | 1.000 | 0.750 | 0.857 | 4 |
| help | 1.000 | 0.750 | 0.857 | 4 |
| news | 1.000 | 1.000 | 1.000 | 24 |
| unsupported | 0.778 | 1.000 | 0.875 | 7 |
| weather | 1.000 | 1.000 | 1.000 | 20 |

Confusion matrix: **expected rows**, **predicted columns**.

| Expected / predicted | both | clarification | greeting | help | news | unsupported | weather |
|---|---:|---:|---:|---:|---:|---:|---:|
| both | 7 | 0 | 0 | 0 | 0 | 0 | 0 |
| clarification | 0 | 4 | 0 | 0 | 0 | 0 | 0 |
| greeting | 0 | 0 | 3 | 0 | 0 | 1 | 0 |
| help | 0 | 0 | 0 | 3 | 0 | 1 | 0 |
| news | 0 | 0 | 0 | 0 | 24 | 0 | 0 |
| unsupported | 0 | 0 | 0 | 0 | 0 | 7 | 0 |
| weather | 0 | 0 | 0 | 0 | 0 | 0 | 20 |

![Intent confusion matrix](docs/figures/intent_confusion.svg)

This manually constructed set is not an independent random sample of real
users and does not establish real-world accuracy.

### 17.4 Conversation Memory

**Objective and method:** Six two-turn mocked scenarios test inheritance,
location change, news context, category change, combined requests and
clarification/resumption. Reset and session isolation are separate non-turn
checks. **Result:** 12/12 conversational turns and 8/8 scenarios passed.
This tests selected scenarios and does not establish correctness for all
conversation histories.

### 17.5 News Deduplication

**Objective and method:** Request five additional articles after five displayed
identifiers, using three mocked candidate pools.

| Candidates | Previously shown excluded | Unseen returned | Identifier overlap | Fulfillment |
|---:|---:|---:|---:|---:|
| 12 | 5 | 5 | 0 | 100% |
| 6 | 5 | 1 | 0 | 20% |
| 5 | 5 | 0 | 0 | 0% |

The scenarios demonstrate full, partial and zero availability, not semantic
story deduplication or future feed availability.

![Offline news continuation fulfillment](docs/figures/deduplication_fulfillment.svg)

### 17.6 Fault Tolerance

**Objective and method:** Inject transient and permanent errors, retry
exhaustion, timeout, malformed data, unavailable provider, partial success and
cache expiration into offline scripted sessions. **Result:** 8/8 expected
handling outcomes; the one recoverable transient case succeeded after one
retry. Partial success retained the independent weather result. The sample
contains only one recoverable case and cannot support a generalized recovery
rate; injected faults were not real outages.

### 17.7 PPALE Lifecycle Verification

**Objective and method:** For five scripted cases — success, clarification,
unsupported input, partial success and failure — compare observed stage order,
expected statuses, one recorded turn, selected memory effects and mock tool
calls against trace events. **Result:** all five cases passed these checks.
Clarification and unsupported input correctly recorded Act as skipped. This
does not prove that every possible trace defect is absent.

## 18. Error Analysis

Two intent examples failed: `Hi there` was labeled greeting but predicted
unsupported; `Can you help me?` was labeled help but predicted unsupported.
The deterministic greeting/help patterns are narrower than natural English.
Both still route to no agent, so the two classification errors did not reduce
the measured routing accuracy. The dataset was manually authored and is not
an independent random sample.

## 19. Security, Privacy and Responsible Data Use

The current providers require no application API credentials. Conversation
state and the UI's message/results history are held in the server process per
Streamlit session, not in application persistent storage. The UI retains
structured results as well as messages until reset or session disposal;
bounded `ConversationMemory` does not bound that separate UI history.

Pydantic validates typed tasks and provider structures. News entries are
treated as untrusted metadata; the UI renders titles and descriptions as text
and checks article links for absolute HTTP(S) URLs without embedded
credentials. The News Agent expects Google News HTTPS links. Provider
attribution and retrieval timestamps are displayed. Article bodies are not
read or independently verified, and the application does not fabricate news
summaries. Weather suggestions are heuristics, not official warnings.

User-facing error paths use safe messages, though internal logs and tracebacks
are not a substitute for a production privacy policy. A targeted scan found
no common credential patterns in project text; it was not an exhaustive
security audit. Provider restrictions and approval must be considered before
distribution.

## 20. Limitations and Threats to Validity

- English-only deterministic recognition and a small manually labeled query
  set limit linguistic generalization.
- Two live performance pairs and one before/after profile provide limited
  evidence; offline results use mocked transport and provider behavior.
- RSS content, provider availability, contracts and permitted usage can
  change; article bodies are not independently verified.
- URL identifiers cannot detect all semantically equivalent stories. Weather
  cache hits still pay MCP initialization cost.
- Google News RSS suitability and mentor approval remain pending; named
  providers require credentials. Both UI themes lack comprehensive manual
  testing.
- News summaries are limited to usable RSS-provided descriptions; the
  application does not retrieve article bodies or fabricate summaries.

### Submission-readiness review

| Severity | Finding and evidence | Disposition |
|---|---|---|
| High — approval | [Provider decision](docs/news_provider_decision.md) records the key-free source deviation and pending mentor approval; RSS usage is restricted. | Confirm suitability and approval before submission/distribution. |
| High — summaries | Usable RSS descriptions are not guaranteed and article bodies are not fetched. | The mandatory summaries requirement is only partially fulfilled. |
| Medium — resources | [UI session history](ui/session.py#L54) appends messages and full results without a history-size limit; only the separate conversation memory is bounded. | Reset limits accumulation; consider a bounded UI history before long-running deployment. |
| Medium — resources | [News server](mcp_servers/news_server.py#L296) checks `MAX_FEED_BYTES` after `httpx` has buffered the response. | The limit rejects oversized feeds but is not a streaming memory bound. |
| Low — execution semantics | [Submission IDs](ui/session.py#L52) retain the latest 500 IDs per session and are marked before execution. | This is bounded duplicate-submission protection, not durable exactly-once processing. |
| High — video | [video_link.txt](video_link.txt) is still a placeholder. | Record the required screencast and provide its public URL before submission. |
| Pending — packaging | The assignment specifies a ZIP name and one submission attempt. | Prepare and check the archive only when approved for final submission. |

The targeted credential scan described in Section 19 is not a complete security
audit.

## 21. Future Work

Possible extensions include broader multilingual parsing, a larger independent
evaluation set, semantic deduplication, weather-cache startup optimization,
additional approved MCP providers, optional LLM-based orchestration, and
larger performance studies. These are proposals, not implemented features.

## 22. Reproducibility

From a fresh project copy in Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m streamlit run app.py
```

From the project root using that environment:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m experiments.run_all
.\.venv\Scripts\python.exe -m experiments.run_all --live
.\.venv\Scripts\python.exe -m experiments.profile_cache
.\.venv\Scripts\python.exe docs\generate_figures.py
```

The offline runner overwrites offline results, summary and environment
metadata; `--live` overwrites those plus live results. The profiling command
contacts the live news provider and overwrites `cache_profile_after.json`.
The figure script reads saved JSON and overwrites only generated SVGs. Back up
observations before rerunning. The pre-optimization profile cannot be
reproduced with the optimized code alone. See
[experiments/README.md](experiments/README.md) for precise conditions.

## 23. Conclusions

The project demonstrates deterministic multi-agent coordination over local MCP
servers, context-aware follow-ups, explicit clarification, bounded recovery,
tracing and result caching. The recorded experiments show benefits for the
tested paired workloads and identify two lexical intent errors. They do not
establish general performance, correctness for arbitrary language, or provider
licensing approval. Approval of source suitability and completion of the
mandatory screencast remain necessary before submission.

## 24. References

### External documentation

1. [Model Context Protocol introduction](https://modelcontextprotocol.io/docs/getting-started/intro).
2. [Official MCP Python SDK repository](https://github.com/modelcontextprotocol/python-sdk).
3. [Open-Meteo weather forecast API](https://open-meteo.com/en/docs).
4. [Open-Meteo geocoding API](https://open-meteo.com/en/docs/geocoding-api).
5. [TheNewsAPI documentation](https://www.thenewsapi.com/documentation).
6. [GNews documentation](https://docs.gnews.io/).
7. [NewsAPI authentication](https://newsapi.org/docs/authentication).
8. [Google News RSS feed and its notice](https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en).
9. [Streamlit documentation](https://docs.streamlit.io/).

### Internal project evidence

- [Architecture](docs/architecture.md) and [news-provider decision](docs/news_provider_decision.md).
- [Experiment methodology](experiments/README.md), [dataset](experiments/intent_dataset.csv),
  [summary](experiments/results/summary.json) and [per-class metrics](experiments/results/intent_metrics.json).
- [Automated tests](tests/) and [pinned requirements](requirements.txt).
