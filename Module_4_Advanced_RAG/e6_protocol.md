\# Experiment E6 — Retrieval Performance Optimization through Caching



\*\*Project:\*\* SDU AI Academic Advisor — Advanced RAG



\*\*Author:\*\* Kamila Orynbekova



\*\*Date:\*\* December 12, 2026



\*\*Status:\*\* Experimental protocol — before implementation and measurement



\## 1. Motivation



University academic advisory systems may receive repeated questions from different students regarding examinations, academic policies, registration, and university regulations.



Repeated retrieval operations introduce redundant embedding computations and vector database searches.



Caching previously retrieved results may reduce computational overhead without compromising retrieval quality.



\## 2. Research Question



Can exact-query retrieval caching reduce mean retrieval latency by at least 30% while preserving retrieval quality?



\## 3. Hypothesis



A bounded in-memory retrieval cache will reduce retrieval latency for repeated questions while preserving the original retrieval results.



\## 4. Experimental Configurations



| Configuration | Description |

|---|---|

| E6-Baseline | Original dense retriever without caching |

| E6-Advanced | Original dense retriever with exact-query LRU caching |



Both configurations will use the same embedding model, vector database, query expansion procedure, knowledge base, and retrieval parameters.



\## 5. Evaluation Metrics



\### Primary Metric



Mean Retrieval Latency (milliseconds).



Relative latency reduction (%) = 100 × (Baseline Latency − Advanced Latency) / Baseline Latency



\### Supporting Metrics



\- Median retrieval latency.

\- P95 retrieval latency.

\- Retrieval throughput.

\- Cache hit rate.

\- Cache miss rate.

\- Recall@5.

\- MRR@5.

\- Retrieved chunk identity and ranking consistency.



\## 6. Success Criteria



The advanced configuration must demonstrate:



1\. At least 30% relative reduction in mean retrieval latency on the primary workload.

2\. Improvement exceeding observed operational fluctuations.

3\. No degradation in Recall@5 or MRR@5.

4\. Identical retrieved chunk IDs and ranking for equivalent requests.



\## 7. Workload Design



The existing retrieval evaluation dataset will be reused.



Each workload will contain 100 requests.



Four workload scenarios will be evaluated:



| Scenario | Unique requests | Repeated requests |

|---|---:|---:|

| W0 — No repetition | 100% | 0% |

| W1 — Low repetition | 80% | 20% |

| W2 — Moderate repetition | 50% | 50% |

| W3 — High repetition | 20% | 80% |



W2 is designated as the primary workload before experimental measurement.



The scenarios represent synthetic operational conditions rather than measured university production traffic.



Unique requests will be constructed from the existing dataset and additional fixed query variants where necessary.



Request sequences will be identical for both configurations and generated reproducibly using fixed random seeds.



\## 8. Cache Configuration



The proposed cache will use:



\- Least Recently Used (LRU) eviction.

\- Maximum capacity of 128 entries.

\- Exact question text and top-k as the cache key.

\- Explicit cache invalidation when the knowledge base or retrieval configuration changes.

\- An initially empty cache for every measured run.



No answer generation or semantic approximation will be cached.



\## 9. Experimental Methodology



1\. Prepare fixed reproducible workloads.

2\. Initialize both retrieval configurations.

3\. Warm up the embedding model outside the measured workload.

4\. Clear the retrieval cache before each measured run.

5\. Execute identical request sequences.

6\. Record per-request latency and retrieved chunk IDs.

7\. Repeat each workload five times.

8\. Calculate aggregate metrics and relative improvements.

9\. Verify retrieval quality preservation.

10\. Analyze performance variability and limitations.



The evaluation will measure retrieval latency only, excluding LLM answer generation and model initialization.



\## 10. Experimental Integrity



This experiment extends the previous retrieval quality and abstention experiments.



All previous results will remain unchanged.



The primary metric, workload scenarios, cache configuration, and success criteria are defined before implementation and measurement.



Performance improvements will be reported for all workload scenarios, including scenarios with no repeated requests.



The experiment does not assume that the target improvement will be achieved.



\## 11. Limitations



Synthetic workloads may not accurately represent real student request distributions.



Exact-query caching benefits repeated identical requests but does not automatically improve semantically equivalent queries.



Caching requires additional memory and appropriate invalidation when university regulations change.



Retrieval latency improvements do not necessarily translate into equivalent end-to-end response latency improvements because LLM generation remains computationally expensive.

