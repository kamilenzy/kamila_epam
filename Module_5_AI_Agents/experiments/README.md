# Experimental evaluation

## Reproduction

Run from the project root using the existing Python 3.12 environment:

```powershell
.\.venv\Scripts\python.exe -m experiments.run_all
.\.venv\Scripts\python.exe -m experiments.run_all --live
.\.venv\Scripts\python.exe -m experiments.profile_cache
```

The default run is offline. `--live` also runs two paired live comparisons and
four live news-cache conditions; it contacts Open-Meteo and Google News RSS.
It uses no API keys. The live feed may change or become unavailable, and its
usage restrictions must be respected. The profiling command performs two live
news requests and writes `cache_profile_after.json`. The recorded
`cache_profile_before.json` was collected before the optimization and cannot
be reproduced with the current optimized code without restoring that baseline.

Results are written under `results/`. An offline run replaces offline files
and `environment.json` but does not erase previously recorded live results.
The existing live files were recorded in the preceding `--live` run. Running
`--live` replaces both offline and live experiment results. Timings and provider
results are observations, not fixed expected values.

## Environment and conditions

The recorded environment was Windows 10 build 19045, Python 3.12.10, and an
Intel64 Family 6 Model 142 Stepping 12 processor. Installed versions and
configuration are those pinned by the project; Streamlit is 1.68.0. No new
dependencies were installed. `environment.json` records the current runner
environment.

Offline trials use the real Supervisor, planner, lifecycle, agents, MCP client
cache and retry logic. An in-process scripted session replaces MCP transport
and providers; its structured fixtures are shared with the existing agent
tests. Thus its tool events count **mock session calls**, not real subprocess
or network operations. Mock timing uses `asyncio.sleep`, so scheduling and
Windows timer resolution affect the measurements. Offline cache expiry uses an
injected monotonic clock. For live cache expiry the same clock is advanced by
121 seconds; the experiment does not wait for the real TTL. Refresh explicitly
bypasses the cache. Fresh, independent caches and equivalent typed memory with
confirmed Almaty coordinates are used for each paired strategy trial.

## Experiments and metrics

* **A:** Ten offline paired trials, each with a fresh cache, 40 ms per mocked
  tool call and alternating strategy order; two paired live trials use actual
  MCP servers and providers. The same combined query and confirmed location
  are used within each pair. The runner records wall time, individual agent
  durations, actual observed tool events, status and completeness. Speedup is
  sequential wall time / parallel wall time. Latency reduction is
  `(sequential - parallel) / sequential * 100`; sequential time is measured,
  never inferred by adding parallel task durations.
* **B:** One miss, equivalent hit, refresh and expired entry, offline and live.
  Records include wall time, tool events, cache event age, original retrieval
  timestamp and identifier consistency. Offline results also compare article
  metadata. The current offline format distinguishes a lookup miss from a
  completed cache store using each event's `outcome`. The saved earlier live
  sample predates that extra field and contains both types of cache event.
  Provider retrieval timestamps naturally differ after fresh calls.
* **C:** The 70-row English dataset in `intent_dataset.csv` was written before
  evaluation and the parser was not changed using its results. Context `none`
  starts empty; `weather` contains the confirmed Almaty coordinates and
  metadata; `news` contains a previously successful AI topic; `both` contains
  both contexts, with news last active. Each row specifies expected intent
  and planned route; route `none` means no agent task. Accuracy is correct
  predictions divided by examples. For each class, precision = TP/(TP+FP),
  recall = TP/(TP+FN), F1 = 2PR/(P+R), and macro-F1 is the unweighted mean
  across classes. Zero denominators give zero. The confusion matrix has
  expected labels as rows and predicted labels as columns. This small,
  manually authored dataset is not an independent random sample of real users.
* **D:** Six two-turn mocked scenarios plus reset and session-isolation
  checks. The summary separates actual conversational turns from the two
  non-turn checks. A scenario passes only when all of its checks pass.
* **E:** Three offline continuation scenarios with candidate pools of 12, 6,
  and 5. Synthetic prior identifiers, candidate counts, exclusions, returned
  identifiers' overlap and fulfillment (returned/requested) are recorded.
  URL-identifier deduplication does not identify semantically equivalent
  stories from different publishers.
* **F:** Eight offline fault scenarios cover a recoverable transient error,
  permanent error, exhaustion, timeout, malformed data, unavailable provider,
  partial success and expiration. Actual mock calls and retry trace events are
  recorded. Recovery rate is successful recovery / recoverable injected cases;
  this run has one recoverable transient case, not a population estimate.
* **G:** Five offline lifecycle cases check recorded stage order and outcomes,
  exactly one conversation turn, selected memory effects, and equality of
  observed mock calls and tool events. Clarification and unsupported requests
  legitimately have a skipped Act stage. These checks do not prove the absence
  of every possible trace defect.

## Observed results

The saved offline run produced 70/70 correct routing labels and 68/70 intent
labels (accuracy 97.14%, macro-F1 0.941). “Hi there” and “Can you help me?”
were classified as unsupported. Per-class metrics and the confusion matrix are
in `intent_metrics.json`; predictions and labels are in CSV and JSON.

| Intent | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| both | 1.000 | 1.000 | 1.000 | 7 |
| clarification | 1.000 | 1.000 | 1.000 | 4 |
| greeting | 1.000 | 0.750 | 0.857 | 4 |
| help | 1.000 | 0.750 | 0.857 | 4 |
| news | 1.000 | 1.000 | 1.000 | 24 |
| unsupported | 0.778 | 1.000 | 0.875 | 7 |
| weather | 1.000 | 1.000 | 1.000 | 20 |

Confusion matrix, expected rows and predicted columns:

| Expected \ Predicted | both | clarification | greeting | help | news | unsupported | weather |
|---|---:|---:|---:|---:|---:|---:|---:|
| both | 7 | 0 | 0 | 0 | 0 | 0 | 0 |
| clarification | 0 | 4 | 0 | 0 | 0 | 0 | 0 |
| greeting | 0 | 0 | 3 | 0 | 0 | 1 | 0 |
| help | 0 | 0 | 0 | 3 | 0 | 1 | 0 |
| news | 0 | 0 | 0 | 0 | 24 | 0 | 0 |
| unsupported | 0 | 0 | 0 | 0 | 0 | 7 | 0 |
| weather | 0 | 0 | 0 | 0 | 0 | 0 | 20 |

The recorded ten offline pairs averaged 0.0631 s parallel and 0.1093 s
sequential, with mean paired speedup 1.74× and mean paired latency reduction
42.1%. Two live pairs averaged 4.747 s parallel and 7.918 s sequential, with
mean paired speedup 1.67× and mean paired latency reduction 40.0%; all four
live requests succeeded with two MCP calls each. These small samples,
especially the two live pairs, do not establish general performance.

The offline memory checks passed 12/12 conversational turns and 8/8 scenarios.
Deduplication returned 5, 1 and 0 unseen articles respectively, with zero
identifier overlap. All eight scripted fault cases had their expected outcome;
the one recoverable transient case succeeded after one retry. All five
lifecycle cases passed the specified checks. See the individual CSV/JSON
files for actual statuses, trace counts, timestamps and other observations.

The live cache profile showed a 2.806 s pre-change hit, including 2.539 s
inside session initialization, versus a 0.006 s post-change hit. Both made
zero MCP tool calls. The initialization interval includes waiting for the
subprocess to become ready; the measured MCP tool round trip on a miss also
includes IPC and server processing, so external network latency is not
isolated. Response aggregation was not timed independently. These are single
observations; weather cache hits still initialize a subprocess.
