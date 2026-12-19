# Multi-Agent Weather & News Assistant

**Author:** Kamila Orynbekova  
**Project:** Module 5 — AI Agents, EPAM TechOrda training

An educational Python application that combines current weather, forecasts,
and recent news in a conversational Streamlit interface. A custom Supervisor
coordinates specialized agents through a deterministic PPALE lifecycle and
local Model Context Protocol (MCP) servers. **No API keys or LLM are required.**
The rule-based parser supports English and does not provide LLM reasoning.

> **Assignment deviation:** The assignment names TheNewsAPI, GNews and NewsAPI
> but also requires no API keys. Their documented authentication requires
> credentials. This project uses Google News RSS instead; mentor approval and
> permitted educational use remain unresolved. Its feed notice limits use
> to personal, non-commercial feed-reader use. See the
> [provider decision](docs/news_provider_decision.md).

## Features

- Current weather, daily forecasts, precipitation probability, and explicitly
  labeled rule-based suggestions using Open-Meteo.
- Latest headlines, topic searches, categories, and source-attributed RSS
  metadata. RSS descriptions are displayed when usable; article bodies are not
  retrieved and summaries are not fabricated, so the summaries requirement is
  only partially fulfilled.
- Combined requests with selectable parallel or sequential execution.
- Session-local conversational context, explicit location disambiguation, and
  bounded news-continuation deduplication.
- PPALE stage and task traces, bounded retries, timeouts, partial results,
  provider-result caching, and session statistics.

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit session]
    UI --> S[Supervisor and PPALE]
    S --> P[Intent Parser and Planner]
    S <--> M[Conversation Memory]
    S --> W[Weather Agent]
    S --> N[News Agent]
    W --> C[MCP client and result cache]
    N --> C
    C -->|stdio| WS[Custom Weather MCP server]
    C -->|stdio| NS[Custom News MCP server]
    WS -->|HTTPS| OM[Open-Meteo APIs]
    NS -->|HTTPS| GN[Google News RSS]
    S --> T[Evaluation, reflection and trace]
    T --> UI
```

The Open-Meteo-backed server is a genuine project-built MCP server, not an
official provider-maintained server. The news MCP server is also project-built.
The assignment explicitly permits a custom orchestrator; LangChain, LlamaIndex
and an LLM are not mandatory. See [architecture](docs/architecture.md) and the
[technical report](report.md) for boundaries and limitations.

| Component | Responsibility |
|---|---|
| Weather Agent | Resolve locations and return current conditions, forecasts, precipitation and heuristic suggestions. |
| News Agent | Retrieve and validate headline, category and topic-search metadata. |
| Supervisor / Planner | Parse and route typed tasks; preserve partial results and task deadlines. |
| Conversation Memory | Keep confirmed location, news context, pending clarification and bounded displayed-article IDs. |

### MCP tools

| Custom server | Tool | Main inputs |
|---|---|---|
| Weather | `geocode_location` | Name; optional country code |
| Weather | `get_weather` | Latitude, longitude, timezone, 2–16 forecast days |
| News | `get_latest_news` | Limit 1–20, language, country, optional category |
| News | `search_news` | Topic, limit 1–20, language, country |

The agent connects over stdio; the server makes HTTPS requests to the
provider. A valid cached news response can avoid starting its MCP process.

### PPALE

**Perceive** parses the query and context; **Plan** creates tasks; **Act**
executes agents; **Learn** updates validated short-term state and selected
article identifiers; **Evaluate** checks completeness and outcomes. Learn
does not train or modify a model. Clarification and unsupported requests can
legitimately skip agent execution.

## Requirements and installation

The assignment specifies Python **3.10+**. Python **3.12.10** is the verified
development environment; compatibility with other Python versions has not been
tested. Internet access is needed for package installation and live providers.
The direct dependency versions are:

| Dependency | Version | Purpose |
|---|---:|---|
| Streamlit | 1.68.0 | Web interface |
| MCP | 2.3.0 | Client/server SDK |
| HTTPX | 0.29.0 | Provider HTTP requests |
| Pydantic | 2.14.4 | Typed validation |
| feedparser | 6.0.14 | RSS parsing |
| AnyIO | 4.16.0 | MCP client asynchronous coordination |
| pytest | 9.2.0 | Automated tests |
| pytest-asyncio | 1.5.0 | Async test support |

From a fresh project copy, in Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On systems with a `python3.12` executable, the corresponding setup is:

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m pip check
./.venv/bin/python -m streamlit run app.py
```

Open the local address printed by Streamlit, usually
<http://localhost:8501>. These commands use a new environment; availability
of the pinned packages on an individual package index is not guaranteed.

## Example conversations

| Use | Query |
|---|---|
| Weather | `What is the weather in Almaty, Kazakhstan?` |
| Rain forecast | `Will it rain tomorrow in London?` |
| News | `Show me five AI news articles.` |
| Category | `Show me three technology headlines.` |
| Combined | `What is the weather in Paris and what are the latest AI news articles?` |

If a city has several matches, select one of the returned candidates. A later
`And tomorrow?` can use the confirmed location. After an AI news request,
`Give me five more` requests unseen identifiers from up to 20 candidates. The
application reports a shortage or no results if the feed lacks enough unseen
items; different URLs about the same event are not semantically deduplicated.

## Controls, caching and traces

The sidebar exposes execution strategy, technical details and reset controls.
Parallel runs independent agents together; sequential runs them in plan order.
The default per-session cache holds up to 512 validated entries: geocoding
24 hours, weather 5 minutes, and news 2 minutes. Refresh bypasses the relevant
cache. Cache age, original retrieval time and expiry are shown when available;
weather hits still start an MCP session. Reset conversation clears chat,
memory and deduplication history but retains the provider cache; clear it
separately or start a new independent session.

The PPALE display and expandable technical dashboard show observed stage,
task, cache, retry and MCP tool events. They do not expose hidden reasoning.

## Tests and experiments

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m experiments.run_all
```

The second command is offline and **overwrites saved offline results**.
`--live` also contacts providers and overwrites both offline and live results.
See [experiment methodology and commands](experiments/README.md).

The saved evaluation contains 10 mocked paired trials and two live paired
trials; all measured combined requests succeeded. Mean wall times were
0.063/0.109 seconds offline and 4.747/7.918 seconds live, parallel/sequential
respectively. On 70 manually authored English queries, intent accuracy was
97.14% and routing accuracy 100%. These small, controlled samples are not
general performance or accuracy guarantees.

## Project layout

```text
app.py                  Streamlit entry point
agents/                 Typed agent contracts, specialists and Supervisor
core/                   Parser, planner, PPALE, memory, reflection and trace
mcp_servers/            Custom weather and news stdio servers
mcp_config/             Local server configuration
ui/                     Session state and result rendering
utils/                  MCP client, cache, logging and deadlines
tests/                  Automated tests and optional live smoke scripts
experiments/            Dataset, runner, methodology and saved results
docs/                   Architecture, provider decision and figures
requirements.txt        Pinned direct dependencies
pytest.ini              Async fixture loop configuration
report.md               Technical report
video_link.txt          Required screencast URL; currently a placeholder
```

## Sources and limitations

Weather data is attributed to [Open-Meteo](https://open-meteo.com/); news
metadata comes from Google News RSS. Linked articles are not fetched or
independently fact-checked. Provider data, availability and terms can change.
English lexical rules can misunderstand phrasing; the evaluation is small and
manually authored. Conversation and UI history are in process, not durable
storage, and the interface has not been comprehensively tested in both
themes. Recovery uses bounded retries, structured errors and preservation of
independent successful results; it does not switch news providers automatically.
A publicly accessible screencast URL is a **mandatory pending deliverable** in
[video_link.txt](video_link.txt). See the [official requirements matrix](report.md#3-requirements-and-acceptance-criteria),
[architecture](docs/architecture.md), and
[provider decision](docs/news_provider_decision.md) for details.
