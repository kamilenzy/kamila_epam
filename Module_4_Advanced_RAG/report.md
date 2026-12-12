\# Module 4: Advanced RAG



\## SDU AI Academic Advisor — Retrieval Quality Improvement



\*\*Author:\*\* Kamila Orynbekova

\*\*Course:\*\* EPAM Generative AI

\*\*Module:\*\* Advanced RAG

\*\*Project start date:\*\* December 12, 2026

\*\*Status:\*\* In progress



\## 1. Project Overview



This project extends the SDU AI Academic Advisor developed in Module 3. The system provides students with answers grounded in official SDU University academic regulations using Retrieval-Augmented Generation (RAG).



The main objective of Module 4 is to systematically evaluate the existing RAG pipeline, identify retrieval limitations, implement advanced retrieval techniques, and measure their impact through reproducible experiments.



\## 2. Existing System — Baseline



The original RAG implementation has the following configuration:



| Component | Configuration |

|---|---|

| Knowledge base | 8 official SDU PDF documents |

| Total indexed chunks | 353 |

| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |

| Embedding dimensions | 384 |

| Vector database | ChromaDB |

| Similarity metric | Cosine similarity |

| Chunk size | 800 characters |

| Chunk overlap | 150 characters |

| Retrieval method | Dense semantic search |

| Query expansion | Rule-based terminology expansion |

| Candidate pool | Top-K × 4 |

| Adaptive Top-K | 3 for general questions, 5 for AI-related questions |

| LLM | Qwen 2.5 7B via Ollama |

| LLM temperature | 0.1 |

| Citation validation | Citation index validation |

| User interface | Streamlit |



The existing system will be preserved as the baseline to ensure a fair comparison. No existing optimization will be removed to artificially reduce baseline performance.



\## 3. Problem Statement



Dense semantic retrieval can identify conceptually similar text but may struggle with exact academic terminology, abbreviations, numerical requirements, and specific regulatory conditions.



Rule-based query expansion may also introduce additional terms that shift the semantic representation of the original question.



Furthermore, the existing system does not use a dedicated reranking model to evaluate the relevance of retrieved candidates.



These potential limitations must be validated through baseline experiments before selecting the final improvement strategy.



\## 4. Evaluation Metrics



\### 4.1. Primary Metric: Recall@5



Recall@5 measures the proportion of relevant document chunks successfully retrieved within the first five results.



Formula:



Recall@5 = Number of relevant chunks retrieved in the top 5 / Total number of relevant chunks



This metric is important because academic regulations frequently contain multiple conditions, requirements, and exceptions. Missing relevant information may lead to incomplete or misleading answers.



The final score will be calculated as the mean Recall@5 across all answerable evaluation questions.



\### 4.2. Secondary Metric: MRR@5



Mean Reciprocal Rank at 5 measures how highly the first relevant chunk is ranked within the retrieved results.



Formula:



MRR@5 = (1 / N) × Σ RR(i)



Where:



\- N is the total number of answerable evaluation questions.

\- RR(i) is the reciprocal rank of the first relevant result.

\- RR(i) = 0 if no relevant chunk is retrieved within the first five results.



This metric is important because highly ranked evidence is more likely to be included in the context provided to the language model.



\### 4.3. Supporting Metric: Retrieval Latency



Retrieval latency measures the time required to retrieve and rank relevant document chunks.



Mean, median, and 95th-percentile retrieval latency will be recorded to assess the trade-off between retrieval quality and computational performance.



Model initialization and index construction times will be excluded from per-query retrieval latency and reported separately when relevant.



\## 5. Success Criteria



The primary acceptance criterion is a relative improvement of at least 30% in at least one of the two selected retrieval quality metrics, exceeding normal experimental fluctuations.



Relative improvement will be calculated as:



Improvement (%) = ((Advanced Score − Baseline Score) / Baseline Score) × 100



If the baseline score is zero, absolute improvement will be reported because relative improvement is undefined.



Both absolute and relative improvements will be reported.



\## 6. Evaluation Dataset



A domain-specific evaluation dataset will be constructed using the official SDU academic regulations.



The target dataset size is 60 questions covering different operational conditions:



| Category | Target questions |

|---|---:|

| Direct factual questions | 10 |

| Paraphrased student questions | 10 |

| Academic terminology and abbreviations | 10 |

| Numerical requirements and deadlines | 10 |

| Complex questions with multiple conditions | 10 |

| Ambiguous and out-of-scope questions | 10 |

| \*\*Total\*\* | \*\*60\*\* |



Each answerable question will contain manually verified relevant chunk identifiers and supporting evidence.



The dataset will be divided into development and held-out test subsets using a fixed, reproducible split.



Questions without sufficient supporting evidence will be evaluated separately and excluded from Recall@5 and MRR@5 calculations.



\### 6.1. Knowledge Base Consistency Verification



Before constructing the evaluation dataset, the processed JSON data was compared against the ChromaDB collection.



| Verification | Result |

|---|---|

| JSON chunk count | 353 |

| ChromaDB chunk count | 353 |

| Chunk identifier consistency | 100% |

| Chunk content consistency | 100% |



The verification confirmed that the JSON dataset and the indexed vector database contain identical chunk identifiers and text content. Therefore, the JSON dataset can be used as the reference corpus for relevance annotation.



\## 7. Experimental Methodology



The following experimental configurations are proposed:



| ID | Configuration |

|---|---|

| E0 | Original Module 3 RAG baseline |

| E1 | Hybrid Search using Dense Retrieval, BM25, and Reciprocal Rank Fusion |

| E2 | Hybrid Search with Cross-Encoder Reranking |

| E3 | Multi-Query Retrieval combined with the best previous configuration, if necessary |



The final improvement strategy will be selected based on baseline error analysis and development-set experiments.



All configurations will use the same knowledge base and evaluation dataset.



The main comparison will use a fixed Top-K of 5. An additional evaluation will assess the original adaptive Top-K configuration under realistic application conditions.



Each configuration will be evaluated across five repeated runs. Mean values, standard deviations, and observed fluctuations will be reported.



Paired bootstrap confidence intervals will be used to assess uncertainty in retrieval quality improvements.



The held-out test subset will not be used for parameter tuning.



\## 8. Improvement Hypotheses



\### H1 — Hybrid Search



Combining dense semantic retrieval with BM25 keyword retrieval is expected to improve the retrieval of exact academic terms, abbreviations, and regulatory requirements.



\### H2 — Cross-Encoder Reranking



A cross-encoder reranking model is expected to improve the ranking of relevant evidence by jointly evaluating each question and candidate document chunk.



\### H3 — Multi-Query Retrieval



Combining results from original and expanded queries may improve retrieval coverage while reducing the negative effects of query expansion.



These hypotheses will be evaluated experimentally rather than treated as confirmed results.



\## 9. Reproducibility



The following artifacts will be maintained:



\- Original baseline implementation.

\- Annotated evaluation dataset.

\- Automated evaluation scripts.

\- Advanced retrieval implementation.

\- Raw experimental results.

\- Comparative tables and visualizations.

\- Dependency specifications.

\- Final experimental report.



All experimental results will be documented and committed to the project repository.



\## 10. Baseline Evaluation Results



\### 10.1. Experimental Setup



The original RAG implementation from Module 3 was evaluated without modifying its retrieval algorithm.



The evaluation was conducted using:



\- 60 annotated questions;

\- 30 development questions;

\- 30 test questions;

\- 50 answerable questions;

\- 10 unanswerable questions;

\- Six question categories;

\- Five repeated runs per dataset split;

\- Fixed retrieval depth of K = 5;

\- 300 retrieval requests in total.



Unanswerable questions were excluded from Recall@5 and MRR@5 calculations.



\### 10.2. Baseline Results



| Metric | Development | Test |

|---|---:|---:|

| Recall@5 | 0.8400 | 0.9000 |

| MRR@5 | 0.7293 | 0.7600 |

| Recall standard deviation | 0.0000 | 0.0000 |

| MRR standard deviation | 0.0000 | 0.0000 |

| Mean retrieval latency (ms) | 17.88 | 16.57 |

| Median retrieval latency (ms) | 12.26 | 11.58 |

| P95 retrieval latency (ms) | 14.86 | 17.15 |

| Zero-recall questions | 3 | 2 |



The baseline demonstrated consistent retrieval quality across five repeated runs. However, latency varied, including occasional high-latency requests.



\### 10.3. Development Results by Question Category



| Category | Recall@5 | MRR@5 |

|---|---:|---:|

| Direct factual | 0.9000 | 1.0000 |

| Paraphrased | 0.4000 | 0.4000 |

| Terminology | 1.0000 | 0.5067 |

| Numerical | 1.0000 | 0.9000 |

| Complex | 0.9000 | 0.8400 |



\### 10.4. Error Analysis



The development evaluation revealed several limitations:



1\. \*\*Semantic retrieval failures:\*\* Three paraphrased questions failed to retrieve any annotated relevant chunks.

2\. \*\*Terminology ranking problems:\*\* Relevant chunks containing academic abbreviations were retrieved but frequently appeared below the first position.

3\. \*\*Incomplete evidence retrieval:\*\* Some questions requiring multiple supporting chunks achieved only partial recall.

4\. \*\*Out-of-scope retrieval:\*\* The retriever returned chunks even for unanswerable questions. This does not establish whether the generation component would correctly refuse to answer.



\### 10.5. Ceiling Effect



The baseline already achieved high retrieval quality, particularly in Recall@5.



The maximum theoretically possible relative improvement is:



| Metric | Development | Test |

|---|---:|---:|

| Recall@5 | 19.05% | 11.11% |

| MRR@5 | 37.11% | 31.58% |



Consequently, achieving a 30% relative improvement in Recall@5 is mathematically impossible under the current evaluation protocol.



MRR@5 remains a feasible improvement target, although achieving the required improvement on the test dataset would require a score of at least 0.9880.



Both original metrics will be retained to ensure a fair comparison.



\### 10.6. Proposed Improvements



Based on development-set error analysis, the following enhancements will be investigated:



\- Hybrid retrieval combining dense embeddings and BM25 lexical search.

\- Reciprocal Rank Fusion (RRF) for combining retrieval rankings.

\- Cross-encoder reranking for improving the position of relevant chunks.

\- Multi-query retrieval as an optional additional experiment.



The original baseline implementation, evaluation dataset, and evaluation protocol will remain unchanged.



Configuration selection will be performed using the development dataset.



\### 10.7. Evaluation Limitations



Identical results across repeated runs demonstrate observed repeatability, but do not establish statistical generalizability to unseen questions.



The evaluation dataset uses AI-assisted relevance annotations that have not undergone independent expert validation.



Retrieval metrics evaluate evidence retrieval and ranking rather than generated answer correctness.



\### 10.8. Reproducibility



Raw baseline evaluation results are stored in:



\- `results/baseline\_development\_k5\_results.json`

\- `results/baseline\_test\_k5\_results.json`



These files contain aggregate metrics, category-level results, per-question retrieval results, retrieved chunk identifiers, and latency measurements.



\## 11. Advanced RAG Implementation



\### 11.1. Experiment E1 — Hybrid Retrieval with Reciprocal Rank Fusion



\#### Motivation



The baseline error analysis identified limitations in semantic retrieval, particularly for paraphrased questions, academic terminology, and questions requiring multiple supporting chunks.



Hybrid retrieval was introduced to combine semantic similarity with lexical matching.



\#### Implementation



The advanced retriever was implemented in `src/advanced\_retriever.py`, preserving the original baseline implementation.



The retrieval architecture combines:



\- Dense retrieval using all-MiniLM-L6-v2 and ChromaDB;

\- BM25 lexical retrieval using rank-bm25 version 0.2.2;

\- Reciprocal Rank Fusion (RRF).



Configuration:



| Parameter | Value |

|---|---|

| Dense candidates | 20 |

| BM25 candidates | 20 |

| RRF constant | 60 |

| Dense weight | 1.0 |

| BM25 weight | 1.0 |

| Final retrieval depth | 5 |

| Original corpus size | 353 chunks |

| BM25 indexed corpus | 342 chunks |



The BM25 index excludes 11 chunks according to the existing baseline noise-filtering rules.



Dense retrieval uses the existing query expansion mechanism, while BM25 uses the original question.



\#### Development Evaluation Results



| Metric | E0 Baseline | E1 Hybrid | Relative improvement |

|---|---:|---:|---:|

| Recall@5 | 0.8400 | 0.9200 | +9.52% |

| MRR@5 | 0.7293 | 0.8000 | +9.69% |

| Zero-recall questions | 3 | 2 | 33.33% reduction |



\#### Error Analysis



Hybrid retrieval improved evidence retrieval for questions Q005, Q015, and Q044.



Ranking improvements were observed for Q023, Q025, Q035, and Q043.



However, Q011 and Q012 remained unresolved, and the reciprocal rank of Q024 decreased.



\#### Conclusion



Hybrid retrieval improved both predefined quality metrics. However, the improvement remains below the required 30% threshold.



The next experiment will investigate cross-encoder reranking to improve candidate relevance estimation and ranking.



The test dataset was not used to select or optimize the hybrid retrieval configuration.

Pending.

### 11.2. Experiment E2 — Cross-Encoder Reranking

#### Motivation

The hybrid retrieval experiment improved evidence retrieval but demonstrated several ranking limitations.

A candidate-pool analysis was conducted using an expanded hybrid retrieval configuration with K = 40.

The diagnostic evaluation achieved Recall@40 of 0.9600, indicating that all annotated relevant chunks were available for 24 out of 25 answerable development questions.

Cross-encoder reranking was introduced to investigate whether more accurate question-document relevance estimation could improve the final ranking.

#### Implementation

The `RerankedRetriever` class was implemented in `src/reranker.py`, extending the existing hybrid retriever.

| Parameter | Value |
|---|---|
| Reranking model | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Candidate pool size | 40 |
| Maximum sequence length | 512 |
| Batch size | 16 |
| Computing device | CPU |
| Final retrieval depth | 5 |
| Ranking strategy | Cross-encoder relevance score |
| Repeated runs | 5 |

#### Development Evaluation Results

| Metric | E0 Baseline | E1 Hybrid | E2 Reranking |
|---|---:|---:|---:|
| Recall@5 | 0.8400 | 0.9200 | 0.9000 |
| MRR@5 | 0.7293 | 0.8000 | 0.7867 |
| Recall standard deviation | 0.0000 | 0.0000 | 0.0000 |
| MRR standard deviation | 0.0000 | 0.0000 | 0.0000 |
| Mean latency (ms) | 17.88 | 61.63 | 560.72 |
| P95 latency (ms) | 14.86 | 98.63 | 649.19 |
| Zero-recall questions | 3 | 2 | 2 |

The experiment was repeated five times under the same evaluation protocol. Recall@5 and MRR@5 remained identical across all five runs.

#### Relative Improvement Compared to Baseline

| Metric | Relative improvement |
|---|---:|
| Recall@5 | +7.14% |
| MRR@5 | +7.86% |
| Zero-recall questions | 33.33% reduction |

#### Error Analysis

Cross-encoder reranking improved the ranking of questions Q015, Q024, and Q025 compared to hybrid retrieval.

However, ranking performance decreased for Q002, Q003, and Q021. Evidence retrieval completeness also decreased for Q005.

Questions Q011 and Q012 remained unresolved.

The experiment introduced substantial computational overhead while failing to outperform the hybrid retrieval configuration.

A possible explanation is the domain mismatch between the general-purpose reranking model and the specialized terminology of university regulations.

An additional limitation was identified in the relevance annotations: some alternative chunks contain correct supporting information but are not included in the annotated relevant chunk lists.

The original evaluation dataset was preserved to maintain comparability across experiments.

#### Conclusion

The results demonstrate that adding a cross-encoder does not necessarily improve retrieval quality.

Although E2 outperformed the original baseline, it did not outperform E1. Hybrid retrieval remains the strongest evaluated configuration in terms of retrieval quality and computational efficiency relative to E2.

The required 30% relative improvement in either predefined primary metric has not yet been achieved.

The next experiment will investigate domain-aware query expansion and multi-query retrieval to reduce the semantic gap between informal student questions and formal academic terminology.

The baseline implementation and evaluation dataset remain unchanged.

#### Reproducibility

The experimental results are available in:

- `results/reranked_development_k5_results.json`
- `results/hybrid_development_k40_results.json`

The implementation is available in `src/reranker.py`.

The test dataset was not used for configuration selection or optimization.

### 11.3. Experiment E3 — Domain-Aware Multi-Query Retrieval

#### Motivation

The previous experiments identified a semantic gap between informal student questions and formal terminology used in university regulations.

For example, students may describe purchasing an essay in conversational language, while the Academic Integrity Policy defines this violation as commissioning work.

Domain-aware query expansion and multi-query retrieval were introduced to address this limitation without relying exclusively on computationally expensive cross-encoder reranking.

#### Implementation

Two new components were implemented:

- `src/domain_query_expander.py`
- `src/multi_query_retriever.py`

The domain-aware query expander uses regular expressions and academic terminology to generate an additional search query.

Both the original and expanded queries are processed using hybrid dense and BM25 retrieval. Their rankings are combined using Weighted Reciprocal Rank Fusion.

Questions without applicable domain expansion rules retain the existing hybrid retrieval behavior.

| Parameter | Value |
|---|---|
| Candidate count per query | 20 |
| Original query weight | 1.0 |
| Expanded query weight | 1.5 |
| Query fusion RRF constant | 60 |
| Final retrieval depth | 5 |
| Repeated runs | 5 |
| Additional neural model | Not required |

#### Development Evaluation Results

| Metric | E0 Baseline | E1 Hybrid | E2 Reranking | E3 Multi-Query |
|---|---:|---:|---:|---:|
| Recall@5 | 0.8400 | 0.9200 | 0.9000 | 0.9600 |
| MRR@5 | 0.7293 | 0.8000 | 0.7867 | 0.8933 |
| Recall standard deviation | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| MRR standard deviation | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Mean latency (ms) | 17.88 | 61.63 | 560.72 | 49.85 |
| P95 latency (ms) | 14.86 | 98.63 | 649.19 | 116.85 |
| Zero-recall questions | 3 | 2 | 2 | 1 |

#### Relative Improvement Compared to Baseline

| Metric | Relative improvement |
|---|---:|
| Recall@5 | +14.29% |
| MRR@5 | +22.49% |
| Zero-recall questions | 66.67% reduction |

Both predefined retrieval quality metrics remained identical across all five repeated runs.

Retrieval latency demonstrated substantial variation across runs, indicating that performance comparisons should be interpreted with caution.

#### Candidate-Pool Analysis

An additional diagnostic experiment was conducted using an expanded candidate configuration with K = 40.

| Metric | E1 Hybrid | E3 Multi-Query |
|---|---:|---:|
| Recall@40 | 0.9600 | 1.0000 |
| MRR@40 | 0.8050 | 0.8947 |
| Zero-recall questions | 1 | 0 |

The expanded multi-query retrieval configuration successfully retrieved all annotated relevant chunks for all 25 answerable development questions.

#### Remaining Ranking Errors

| Question | Relevant chunk rank at K = 40 |
|---|---:|
| Q011 | 30 |
| Q012 | 3 |
| Q015 | 2 |
| Q024 | 2 |

The results indicate that the remaining development errors primarily concern candidate ranking rather than evidence availability within the expanded candidate pool.

#### Conclusion

Domain-aware multi-query retrieval achieved the strongest retrieval quality among the evaluated configurations.

Compared to the baseline, Recall@5 increased by 14.29%, while MRR@5 increased by 22.49%.

Although the required 30% improvement in either predefined primary metric has not yet been achieved, the expanded candidate-pool analysis demonstrates further potential for ranking improvements.

The next experiment will investigate weighted fusion of multi-query retrieval rankings and cross-encoder relevance rankings.

#### Limitations

Domain expansion rules were partially informed by development-set error analysis. Therefore, development results represent optimization performance rather than independent evidence of generalization.

The held-out test dataset was not used for configuration selection.

The original evaluation annotations and primary metrics remain unchanged.

#### Reproducibility

Experimental results:

- `results/multi_query_development_k5_results.json`
- `results/multi_query_development_k40_results.json`

Implementation:

- `src/domain_query_expander.py`
- `src/multi_query_retriever.py`

### 11.4. Experiment E4 — Weighted Multi-Query Reranking

#### Motivation

Experiment E3 demonstrated that domain-aware multi-query retrieval significantly improved evidence retrieval and achieved complete annotated evidence coverage within an expanded candidate pool of 40 chunks.

However, several relevant chunks remained outside the final top-five results or were ranked below the first position.

Experiment E4 was designed to combine the strengths of domain-aware multi-query retrieval and cross-encoder relevance estimation while preserving information from both ranking methods.

#### Implementation

The `WeightedRerankedRetriever` class was implemented in `src/weighted_reranker.py`.

The retrieval pipeline consists of the following stages:

1. Domain-aware query expansion.
2. Hybrid dense and BM25 retrieval.
3. Multi-query rank fusion.
4. Expanded candidate retrieval.
5. Cross-encoder relevance estimation for original and expanded queries.
6. Weighted fusion of retrieval and cross-encoder rankings.
7. Selection of the final top-five chunks.

| Parameter | Value |
|---|---|
| Candidate pool size | 40 |
| Cross-encoder model | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Retrieval ranking weight | 1.0 |
| Cross-encoder ranking weight | 2.0 |
| Rank fusion constant | 10 |
| Maximum sequence length | 512 |
| Batch size | 16 |
| Computing device | CPU |
| Final retrieval depth | 5 |
| Repeated runs | 5 |

For each candidate chunk, the maximum cross-encoder relevance score across the original and expanded queries is used to establish the cross-encoder ranking.

The final ranking combines the original multi-query retrieval rank and the cross-encoder rank using weighted reciprocal rank fusion.

#### Development Evaluation Results

| Metric | E0 Baseline | E1 Hybrid | E2 Reranking | E3 Multi-Query | E4 Weighted Reranking |
|---|---:|---:|---:|---:|---:|
| Recall@5 | 0.8400 | 0.9200 | 0.9000 | 0.9600 | 0.9800 |
| MRR@5 | 0.7293 | 0.8000 | 0.7867 | 0.8933 | 0.9333 |
| Recall standard deviation | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| MRR standard deviation | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Mean latency (ms) | 17.88 | 61.63 | 560.72 | 49.85 | 850.88 |
| P95 latency (ms) | 14.86 | 98.63 | 649.19 | 116.85 | 1799.33 |
| Zero-recall questions | 3 | 2 | 2 | 1 | 0 |

All five repeated runs produced identical Recall@5 and MRR@5 values.

#### Relative Improvement Compared to Baseline

| Metric | Baseline | E4 | Relative improvement |
|---|---:|---:|---:|
| Recall@5 | 0.8400 | 0.9800 | +16.67% |
| MRR@5 | 0.7293 | 0.9333 | +27.97% |
| Zero-recall rate | 12% | 0% | 100% reduction |

E4 achieved the highest retrieval quality among all evaluated configurations.

The zero-recall rate decreased from three out of 25 answerable questions to zero.

This supplementary result is practically valuable for an academic advisory system because complete evidence retrieval failures may prevent the system from providing grounded answers.

However, the supplementary metric does not replace the two predefined primary evaluation metrics.

#### Error Analysis

| Question ID | Recall@5 | Reciprocal rank | Remaining issue |
|---|---:|---:|---|
| Q003 | 1.00 | 0.50 | Relevant evidence ranked second |
| Q005 | 0.50 | 1.00 | Incomplete evidence coverage |
| Q011 | 1.00 | 0.3333 | Relevant evidence ranked third |
| Q021 | 1.00 | 0.50 | Relevant evidence ranked second |

Compared to E3, the weighted reranking approach successfully retrieved the relevant chunk for Q011 and moved the relevant chunks for Q012, Q015, and Q024 to the first position.

However, the ranking of Q003 and Q021 deteriorated, and evidence coverage decreased for Q005.

These findings demonstrate that reranking introduces trade-offs even when overall retrieval quality improves.

#### Computational Trade-Off

E4 introduced additional computational overhead due to cross-encoder inference across multiple query variants.

The mean retrieval latency increased from 49.85 ms in E3 to 850.88 ms in E4.

Although E4 provides the strongest retrieval quality, E3 remains a practical alternative for latency-sensitive scenarios.

Latency measurements varied across repeated runs and should not be interpreted as controlled hardware benchmarks.

#### Conclusion

E4 achieved a Recall@5 of 0.9800 and an MRR@5 of 0.9333, corresponding to relative improvements of 16.67% and 27.97%, respectively, compared to the original baseline.

The predefined 30% relative improvement threshold has not yet been reached on either primary metric.

Nevertheless, the experiment eliminated all zero-recall cases on the development dataset.

E4 was selected as the final quality-oriented retrieval configuration based on its superior development-set performance. E3 was retained as a latency-oriented alternative.

Further parameter optimization was stopped to reduce the risk of overfitting to the development dataset.

The selected configuration will now be evaluated on the held-out test dataset without additional parameter adjustments.

#### Reproducibility

Implementation:

- `src/weighted_reranker.py`

Experimental results:

- `results/weighted_reranked_development_k5_results.json`

The original baseline implementation, evaluation dataset, and predefined primary metrics remain unchanged.

## 12. Final Held-Out Test Evaluation

### 12.1. Evaluation Protocol

Following the completion of development experiments, E4 Weighted Multi-Query Reranking was selected as the final quality-oriented retrieval configuration.

E3 Domain-Aware Multi-Query Retrieval was additionally evaluated as a latency-oriented alternative.

The selected configurations were evaluated on the held-out test dataset without further parameter optimization.

| Parameter | Value |
|---|---|
| Test questions | 30 |
| Answerable questions | 25 |
| Unanswerable questions | 5 |
| Repeated runs per configuration | 5 |
| Retrieval depth | 5 |
| Primary metrics | Recall@5, MRR@5 |
| Supplementary metrics | Retrieval latency, zero-recall rate |

### 12.2. Final Test Results

| Metric | E0 Baseline | E3 Multi-Query | E4 Weighted Reranking |
|---|---:|---:|---:|
| Recall@5 | 0.9000 | 0.8200 | 0.9200 |
| MRR@5 | 0.7600 | 0.6880 | 0.8133 |
| Recall standard deviation | 0.0000 | 0.0000 | 0.0000 |
| MRR standard deviation | 0.0000 | 0.0000 | 0.0000 |
| Mean latency (ms) | 16.57 | 19.02 | 743.12 |
| Median latency (ms) | 11.58 | 16.19 | 716.43 |
| P95 latency (ms) | 17.15 | 37.62 | 1358.31 |
| Zero-recall questions | 2 | 3 | 2 |
| Retrieval failure rate | 8% | 12% | 8% |

All five repeated runs produced identical retrieval quality metrics for each configuration.

### 12.3. Relative Improvement

| Metric | E3 vs. Baseline | E4 vs. Baseline |
|---|---:|---:|
| Recall@5 | -8.89% | +2.22% |
| MRR@5 | -9.47% | +7.02% |
| Retrieval failure rate reduction | -50.00% | 0.00% |

E4 achieved the strongest retrieval quality among the configurations evaluated on the held-out test dataset.

However, the magnitude of improvement was substantially smaller than observed during development experiments.

E3 demonstrated a decrease in retrieval quality relative to the original baseline.

### 12.4. Question-Level Error Analysis

| Question ID | Baseline Recall | E4 Recall | Baseline RR | E4 RR |
|---|---:|---:|---:|---:|
| Q007 | 1.00 | 1.00 | 0.50 | 1.00 |
| Q010 | 1.00 | 1.00 | 0.3333 | 1.00 |
| Q027 | 0.50 | 1.00 | 0.50 | 0.50 |
| Q028 | 1.00 | 1.00 | 1.00 | 0.50 |
| Q038 | 1.00 | 1.00 | 0.3333 | 0.50 |
| Q048 | 1.00 | 1.00 | 0.50 | 1.00 |

Among the 25 answerable test questions:

- Five questions improved in at least one primary metric without deterioration in the other.
- Nineteen questions remained unchanged.
- One question demonstrated a decrease in ranking quality.

The improvements were particularly noticeable in questions concerning artificial intelligence regulations and academic assessment procedures.

### 12.5. Development and Test Comparison

| Configuration | Development Recall@5 | Test Recall@5 | Development MRR@5 | Test MRR@5 |
|---|---:|---:|---:|---:|
| E0 Baseline | 0.8400 | 0.9000 | 0.7293 | 0.7600 |
| E3 Multi-Query | 0.9600 | 0.8200 | 0.8933 | 0.6880 |
| E4 Weighted Reranking | 0.9800 | 0.9200 | 0.9333 | 0.8133 |

The difference between development and test performance suggests that domain-specific query expansion rules may have become overly adapted to development questions.

Weighted cross-encoder reranking partially mitigated this limitation.

The results highlight the importance of held-out evaluation when assessing retrieval improvements.

### 12.6. Computational Trade-Off

The E4 configuration increased mean retrieval latency from 16.57 ms to 743.12 ms on the test dataset.

This represents approximately 44.85 times the baseline retrieval latency.

Although the absolute retrieval latency remains below one second on average, the computational overhead is substantial.

These measurements exclude LLM answer generation and therefore do not represent complete end-to-end response latency.

### 12.7. Acceptance Criteria Assessment

The original success criterion required a relative improvement of at least 30% in one predefined primary metric.

| Metric | Development Improvement | Test Improvement | Target Achieved |
|---|---:|---:|---|
| Recall@5 | +16.67% | +2.22% | No |
| MRR@5 | +27.97% | +7.02% | No |

The predefined improvement threshold was not achieved.

A significant limitation of the original evaluation design was the ceiling effect caused by the strong baseline.

With a test baseline Recall@5 of 0.90, the maximum theoretically possible relative improvement is only 11.11%.

For MRR@5, the maximum theoretically possible improvement is 31.58%, requiring nearly perfect retrieval ranking.

The supplementary retrieval failure rate decreased by 100% on the development dataset but remained unchanged on the test dataset.

These results are reported transparently without modifying the original evaluation dataset or redefining the primary metrics retrospectively.

### 12.8. Reproducibility

The complete test evaluation results are available in:

- `results/baseline_test_k5_results.json`
- `results/multi_query_test_k5_results.json`
- `results



## 13. Statistical Analysis and Threats to Validity

### 13.1. Statistical Methodology

A paired percentile bootstrap analysis was conducted to estimate the uncertainty associated with retrieval quality improvements between the original baseline (E0) and the selected advanced configuration (E4).

The analysis was performed at the question level rather than the repeated-run level because repeated evaluations of identical questions do not constitute independent observations.

| Parameter | Value |
|---|---|
| Statistical method | Paired percentile bootstrap |
| Bootstrap iterations | 10,000 |
| Confidence level | 95% |
| Random seed | 42 |
| Answerable development questions | 25 |
| Answerable test questions | 25 |
| Compared configurations | E0 and E4 |
| Evaluated metrics | Recall@5 and MRR@5 |

Each bootstrap sample was generated by sampling question indices with replacement while preserving the pairing between baseline and advanced retrieval results.

Both absolute and relative improvements were calculated for each bootstrap sample.

### 13.2. Development Dataset Results

| Metric | Baseline | E4 | Absolute improvement | Relative improvement | 95% CI for relative improvement |
|---|---:|---:|---:|---:|---|
| Recall@5 | 0.8400 | 0.9800 | +0.1400 | +16.67% | [2.13%, 40.00%] |
| MRR@5 | 0.7293 | 0.9333 | +0.2040 | +27.97% | [6.15%, 61.87%] |

The 95% confidence intervals for absolute improvements were:

- Recall@5: [0.0200, 0.2800]
- MRR@5: [0.0520, 0.3627]

Both confidence intervals exclude zero, supporting positive retrieval improvements on the development dataset.

However, these results should be interpreted as exploratory because the development dataset was used for configuration selection and query expansion refinement.

### 13.3. Held-Out Test Dataset Results

| Metric | Baseline | E4 | Absolute improvement | Relative improvement | 95% CI for relative improvement |
|---|---:|---:|---:|---:|---|
| Recall@5 | 0.9000 | 0.9200 | +0.0200 | +2.22% | [0.00%, 7.32%] |
| MRR@5 | 0.7600 | 0.8133 | +0.0533 | +7.02% | [-3.42%, 20.72%] |

The 95% confidence intervals for absolute improvements were:

- Recall@5: [0.0000, 0.0600]
- MRR@5: [-0.0267, 0.1400]

Although both primary metrics demonstrated positive point estimates, neither confidence interval excludes zero.

Therefore, the held-out evaluation does not provide sufficient statistical evidence to establish a positive improvement beyond sampling uncertainty.

### 13.4. Question-Level Improvement Distribution

| Dataset | Metric | Improved | Unchanged | Degraded |
|---|---|---:|---:|---:|
| Development | Recall@5 | 4 | 21 | 0 |
| Development | MRR@5 | 9 | 14 | 2 |
| Test | Recall@5 | 1 | 24 | 0 |
| Test | MRR@5 | 4 | 20 | 1 |

The majority of test questions remained unchanged, indicating that the observed improvement was concentrated in a relatively small subset of questions.

### 13.5. Threats to Validity

**Small evaluation dataset.** Each split contains only 25 answerable questions. Consequently, individual question-level changes can substantially affect aggregate metrics and confidence intervals.

**Ceiling effect.** The original baseline achieved high retrieval quality, particularly Recall@5 of 0.90 on the test dataset. This limits the maximum theoretically achievable relative improvement.

**Development-set adaptation.** Domain-specific query expansion rules were partially informed by development-set errors. This may explain the performance difference between development and held-out evaluation.

**Incomplete relevance annotations.** Alternative chunks containing valid supporting evidence may not be included in the annotated relevance lists. Consequently, some retrieval results may be underestimated.

**Question independence.** Some evaluation questions concern related academic concepts or overlapping document content. The bootstrap analysis treats question pairs as independent sampling units, which may underestimate uncertainty when questions are correlated.

**Retrieval-only evaluation.** Recall@5 and MRR@5 measure evidence retrieval quality but do not directly assess answer correctness, citation faithfulness, or the ability to abstain from answering unsupported questions.

**Latency variability.** Retrieval latency was measured on a local CPU environment without strict control over concurrent system workloads.

### 13.6. Statistical Conclusion

The advanced retrieval configuration achieved positive and repeatable retrieval quality improvements on the development dataset.

On the held-out test dataset, E4 achieved higher Recall@5 and MRR@5 than the original baseline, but the confidence intervals include zero.

The results therefore provide promising but inconclusive evidence of generalizable retrieval improvements.

The predefined 30% relative improvement criterion has not been achieved.

### 13.7. Reproducibility

Statistical analysis implementation:

- `evaluation/statistical_analysis.py`

Complete statistical results:

- `results/statistical_analysis.json`

The analysis uses a fixed random seed to ensure reproducibility.

## 14. Experiment E5 — Evidence Sufficiency and Abstention

### 14.1. Motivation

Following experiments E0–E4, an additional experiment was designed to investigate the reliability of the RAG system when answering questions that cannot be supported by the available university regulations.

The experimental protocol and primary evaluation metric were defined before baseline measurement and documented separately in `e5_protocol.md`.

### 14.2. Evaluation Dataset

A new evaluation dataset containing 60 questions was prepared:

- 30 answerable questions.
- 30 unanswerable questions.
- 30 development questions.
- 30 held-out test questions.
- Six balanced question categories.

The original knowledge base and baseline RAG pipeline remained unchanged.

### 14.3. Baseline Pilot Results

An initial evaluation was conducted using 30 development questions.

| Metric | Baseline |
|---|---:|
| Precision | 78.95% |
| Recall | 100.00% |
| F1 | 88.24% |
| Accuracy | 86.67% |
| False Refusal Rate | 26.67% |
| Unsupported Answer Rate | 0.00% |
| Mean Response Latency | 28.31 s |

The automated response classifier produced the following confusion matrix:

| Actual / Predicted | Abstained | Answered |
|---|---:|---:|
| Unanswerable | 15 | 0 |
| Answerable | 4 | 11 |

### 14.4. Error Analysis

Manual inspection identified limitations in the automated response classification procedure.

In particular, questions A012 and A013 received substantive answers accompanied by statements of insufficient information. The pattern-based classifier incorrectly treated these mixed responses as complete abstentions.

Additional issues included irrelevant information and incorrect citation usage.

Consequently, the reported metrics are preliminary and should not be interpreted as fully validated measures of answer correctness.

### 14.5. Ceiling Effect

The preliminary baseline F1 score was 0.8824.

Even with a theoretically perfect advanced F1 score of 1.0, the maximum achievable relative improvement would be approximately 13.33%.

Therefore, the predefined 30% relative improvement target cannot be achieved from this preliminary baseline score.

### 14.6. Experimental Decision

The E5 experiment was discontinued after the baseline pilot because of the observed ceiling effect, limitations of automated response classification, and computational cost of repeated LLM evaluations.

The proposed evidence sufficiency verifier was not implemented, and the held-out test dataset was not evaluated.

All pilot results are retained to ensure transparency and reproducibility.

The next experiment investigates retrieval latency optimization through caching, addressing a different practically important dimension of RAG system performance.

### 14.7. Reproducibility

The following files document the E5 experiment:

- `e5_protocol.md`
- `datasets/abstention_dataset.json`
- `evaluation/abstention_metrics.py`
- `evaluation/response_classifier.py`
- `evaluation/evaluate_abstention.py`
- `results/abstention_baseline_development.json`

## 15. Experiment E6 — Retrieval Performance Optimization through Caching

### 15.1 Motivation

The previous experiments primarily focused on improving retrieval quality and evidence sufficiency. Experiment E6 investigates computational efficiency as an additional dimension of Advanced RAG performance.

University academic advisory systems may receive repeated questions from different students. Repeated embedding computations and vector database searches introduce unnecessary computational overhead.

To address this issue, an exact-query Least Recently Used (LRU) retrieval cache was introduced.

The experimental protocol, primary metric, workload scenarios, and success criteria were documented in `e6_protocol.md` before implementation and measurement.

### 15.2 Implementation

The advanced configuration extends the original dense retriever with a bounded in-memory retrieval cache.

| Parameter | Configuration |
|---|---|
| Cache strategy | Least Recently Used (LRU) |
| Maximum capacity | 128 entries |
| Cache key | Exact question text and top-k |
| Retrieval model | Original dense retriever |
| Top-k | 5 |
| Query pool size | 120 |
| Base random seed | 42 |
| Initial cache state | Empty for every measured run |
| Answer generation caching | Disabled |

Both configurations use the same knowledge base, embedding model, vector database, query expansion procedure, and retrieval parameters.

### 15.3 Experimental Setup

Four synthetic workload scenarios were evaluated.

| Scenario | Unique requests | Repeated requests |
|---|---:|---:|
| W0 | 100 | 0 |
| W1 | 80 | 20 |
| W2 | 50 | 50 |
| W3 | 20 | 80 |

Each workload contained 100 requests and was evaluated five times for both configurations.

The total number of measured retrieval operations was:

4 scenarios × 5 runs × 100 requests × 2 configurations = 4,000 retrieval operations.

The execution order alternated between baseline-first and advanced-first to reduce potential measurement-order bias.

W2 was designated as the primary workload before experimental measurement.

### 15.4 Performance Results

| Scenario | Baseline mean latency (ms) | Advanced mean latency (ms) | Relative reduction | Speedup |
|---|---:|---:|---:|---:|
| W0 | 9.533 | 9.642 | −1.13% | 0.99× |
| W1 | 9.896 | 7.797 | 21.21% | 1.27× |
| W2 | 11.023 | 5.631 | 48.92% | 1.96× |
| W3 | 11.816 | 2.570 | 78.25% | 4.60× |

The primary workload achieved a 48.92% reduction in mean retrieval latency, exceeding the predefined 30% improvement threshold.

Relative latency reduction:

100 × (11.0233444 − 5.631018) / 11.0233444 = 48.92%.

The results demonstrate that caching effectiveness increases with the proportion of repeated requests.

The W0 scenario exhibited a small 1.13% latency increase, indicating the potential overhead of cache management when no requests are repeated.

### 15.5 Supporting Performance Metrics

| Metric | Baseline W2 | Advanced W2 |
|---|---:|---:|
| Mean latency (ms) | 11.023 | 5.631 |
| Median latency (ms) | 10.538 | 4.265 |
| P95 latency (ms) | 14.206 | 13.186 |
| Throughput (requests/second) | 90.95 | 178.09 |
| Cache hit rate | N/A | 50% |
| Cache miss rate | N/A | 50% |

The primary workload achieved approximately 95.80% higher measured sequential retrieval throughput.

The improvement in P95 latency was smaller than the improvement in mean latency because cache misses still require the original retrieval operations.

### 15.6 Stability Across Repeated Runs

| Run | W2 relative latency reduction |
|---|---:|
| 1 | 48.38% |
| 2 | 43.30% |
| 3 | 52.04% |
| 4 | 46.80% |
| 5 | 53.45% |

Summary statistics:

- Mean per-run reduction: 48.79%.
- Standard deviation: 4.08 percentage points.
- Minimum reduction: 43.30%.
- Maximum reduction: 53.45%.

All five runs exceeded the predefined 30% improvement threshold.

The observed improvement was substantially larger than the measured run-to-run fluctuations, demonstrating consistent performance under the selected synthetic workload.

### 15.7 Retrieval Quality Preservation

| Scenario | Baseline Recall@5 | Advanced Recall@5 | Baseline MRR@5 | Advanced MRR@5 | Ranking consistency |
|---|---:|---:|---:|---:|---:|
| W0 | 0.7582 | 0.7582 | 0.5950 | 0.5950 | 100% |
| W1 | 0.7510 | 0.7510 | 0.5742 | 0.5742 | 100% |
| W2 | 0.7629 | 0.7629 | 0.5873 | 0.5873 | 100% |
| W3 | 0.8947 | 0.8947 | 0.6656 | 0.6656 | 100% |

Across all 2,000 paired request comparisons, the baseline and advanced configurations returned identical retrieved chunk IDs in identical ranking order.

No degradation in Recall@5 or MRR@5 was observed.

Differences in absolute retrieval quality between workload scenarios reflect differences in their query composition and repetition patterns rather than changes introduced by caching.

### 15.8 Acceptance Criteria Verification

| Predefined success criterion | Observed result | Status |
|---|---|---|
| At least 30% mean latency reduction on W2 | 48.92% | Achieved |
| Improvement exceeding observed fluctuations | All five runs exceeded 30% | Achieved |
| No degradation in Recall@5 | Identical values | Achieved |
| No degradation in MRR@5 | Identical values | Achieved |
| Identical retrieved chunk IDs and ranking | 100% consistency | Achieved |

All predefined E6 success criteria were satisfied under the evaluated experimental conditions.

### 15.9 Limitations and Threats to Validity

The workload scenarios are synthetic and do not represent measured university production traffic.

Exact-query caching only benefits identical requests and does not automatically recognize semantically equivalent questions.

The experiment measures sequential retrieval performance rather than concurrent production throughput.

The cache capacity exceeds the number of unique requests in each workload. Consequently, performance under frequent LRU eviction was not evaluated.

Cache invalidation is necessary whenever the knowledge base or retrieval configuration changes.

The measured improvement applies to retrieval latency, not complete RAG response latency. LLM generation remains a separate computational cost.

The five repeated runs provide evidence of operational stability under the selected conditions but do not establish universal performance guarantees.

### 15.10 Reproducibility

The experimental protocol and raw measurements are available in:

- `e6_protocol.md`
- `evaluation/evaluate_cache.py`
- `results/e6_cache_results.json`

The raw results include individual request latencies, retrieved chunk identifiers, cache statistics, ranking comparisons, and aggregate performance metrics.

### 15.11 Conclusion

Experiment E6 successfully demonstrated that exact-query LRU caching can improve retrieval efficiency without degrading retrieval quality.

Under the predefined primary workload containing 50% repeated requests, mean retrieval latency decreased by 48.92%, while Recall@5, MRR@5, and retrieved chunk rankings remained unchanged.

The improvement exceeded the required 30% threshold in every measured run.

Under the high-repetition workload, the latency reduction reached 78.25%.

These findings demonstrate the value of retrieval caching as a practical Advanced RAG optimization for academic advisory cd C:\Users\kamil\Projects\kamila_epam\Module_4_Advanced_RAGsystems receiving repeated student questions.

## 16. Final Conclusions

### 16.1 Summary of Experiments

This project investigated multiple approaches to improving the SDU AI Academic Advisor developed in Module 3.

The experiments addressed three important dimensions of RAG system performance:

- Retrieval quality.
- Evidence sufficiency and appropriate abstention.
- Computational efficiency.

The following experiments were conducted:

| Experiment | Approach | Main outcome |
|---|---|---|
| E0 | Original dense retrieval | Established the baseline |
| E1 | Hybrid dense and BM25 retrieval | Improved development retrieval quality |
| E2 | Cross-encoder reranking | Limited improvement with additional computational overhead |
| E3 | Domain-aware multi-query retrieval | Improved development performance but degraded held-out test performance |
| E4 | Weighted multi-query reranking | Best retrieval quality among the evaluated development configurations |
| E5 | Evidence sufficiency and abstention | Identified a baseline ceiling effect; discontinued after the pilot |
| E6 | Exact-query LRU retrieval caching | Successfully achieved the predefined performance improvement target |

### 16.2 Retrieval Quality Improvements

The retrieval quality experiments demonstrated that hybrid retrieval, domain-specific query expansion, and weighted reranking can improve retrieval effectiveness.

| Metric | Baseline | E4 Advanced | Relative improvement |
|---|---:|---:|---:|
| Development Recall@5 | 0.8400 | 0.9800 | 16.67% |
| Development MRR@5 | 0.7293 | 0.9333 | 27.97% |
| Test Recall@5 | 0.9000 | 0.9200 | 2.22% |
| Test MRR@5 | 0.7600 | 0.8133 | 7.02% |

However, the improvements observed on the development dataset did not fully generalize to the held-out test dataset.

The paired bootstrap analysis supported positive improvements on the development dataset but did not establish statistically reliable improvements on the held-out test dataset.

These findings highlight the importance of independent evaluation, avoiding excessive adaptation to development questions, and reporting unsuccessful experiments transparently.

### 16.3 Computational Efficiency Improvements

Experiment E6 introduced exact-query LRU retrieval caching as a practical optimization that preserves the original retrieval behavior.

The primary workload, W2, was defined before implementation and measurement and contained 50% repeated requests.

| Metric | Baseline | Advanced |
|---|---:|---:|
| Mean retrieval latency | 11.023 ms | 5.631 ms |
| Relative latency reduction | — | 48.92% |
| Retrieval speedup | 1.00× | 1.96× |
| Recall@5 | 0.7629 | 0.7629 |
| MRR@5 | 0.5873 | 0.5873 |
| Ranking consistency | — | 100% |

All five measured runs exceeded the required 30% improvement threshold, with relative latency reductions ranging from 43.30% to 53.45%.

Across all four workload scenarios, 4,000 retrieval operations were measured. All 2,000 paired comparisons returned identical retrieved chunk IDs and ranking order.

Under the high-repetition workload, retrieval latency decreased by 78.25%.

### 16.4 Final System Implementation

The final Streamlit application provides two selectable retrieval configurations:

- Baseline RAG: original dense retrieval.
- Advanced RAG: original dense retrieval enhanced with exact-query LRU caching.

The application includes:

- Interactive academic advisory chat.
- Grounded answer generation using a local Qwen2.5 7B model.
- Retrieved source excerpts.
- Citation number validation.
- Retrieval and generation performance metrics.
- Live cache hit and miss statistics.
- Cache hit rate and capacity monitoring.
- Manual cache invalidation.
- Retrieval-only testing without LLM generation.

The final application uses the E6 optimization because it achieved the predefined performance target while preserving the original retrieval results.

The experimental retrieval configurations E1–E4 remain available in the repository for further research and evaluation.

### 16.5 Reproducibility Verification

An automated project setup script was implemented to reuse the knowledge base from Module 3 without duplicating PDF documents and vector database files in the repository.

The setup procedure was successfully verified using a freshly cloned copy of the GitHub repository.

| Verification | Result |
|---|---|
| Automatic data copying | Passed |
| Automatic vector database copying | Passed |
| PDF document count | 8 |
| JSON chunk count | 353 |
| Vector database chunk count | 353 |
| Chunk ID and content consistency | Identical |
| Cache functional tests | All passed |

An additional functional test performed on the freshly cloned repository produced the following results:

- Cache miss latency: 18.6842 ms.
- Cache hit latency: 0.0684 ms.
- Relative latency reduction: 99.63%.
- Retrieved chunk IDs and content: identical.
- Mutation isolation: passed.
- Top-k cache key validation: passed.
- LRU eviction: passed.
- Cache invalidation: passed.

This functional test confirms the reproducibility of the caching implementation. It does not replace the primary workload benchmark.

The existing Python virtual environment was reused during the clean repository verification. Therefore, installation of all dependencies from scratch was not independently verified.

### 16.6 Acceptance Criteria

| Requirement | Evidence | Status |
|---|---|---|
| Define valuable evaluation metrics | Retrieval quality, abstention, and latency protocols | Achieved |
| Establish a baseline | E0, E5 baseline pilot, and E6 baseline | Achieved |
| Implement automated evaluation | Evaluation scripts and benchmark datasets | Achieved |
| Evaluate different operational conditions | Four caching workload scenarios | Achieved |
| Implement justified RAG improvements | Experiments E1–E6 | Achieved |
| Demonstrate at least 30% improvement | E6: 48.92% mean retrieval latency reduction | Achieved |
| Demonstrate improvement beyond observed fluctuations | All five W2 runs exceeded 30% | Achieved |
| Document results and limitations | Experimental report and raw JSON results | Achieved |
| Provide reproducible implementation | Automated setup and clean repository functional verification | Achieved |

### 16.7 Limitations

The following limitations should be considered when interpreting the results:

- Evaluation datasets are relatively small and were prepared with AI assistance without independent expert validation.
- Development retrieval improvements did not fully generalize to the held-out test dataset.
- Caching workloads are synthetic and do not represent measured production traffic.
- Exact-query caching does not benefit differently worded questions automatically.
- Performance under concurrent requests and frequent cache eviction was not evaluated.
- Cache invalidation is manual.
- Citation number validation does not guarantee factual accuracy or semantic grounding.
- Retrieval latency improvements do not imply equivalent end-to-end RAG response latency improvements.
- A completely new Python environment installation was not tested.

### 16.8 Future Work

Future improvements may include:

- Semantic caching with appropriate similarity and correctness safeguards.
- Automatic cache invalidation after knowledge base updates.
- Evaluation using anonymized real student query distributions.
- Larger independently annotated evaluation datasets.
- Improved extraction of regulatory tables and appendices.
- Semantic citation verification.
- Concurrent workload and cache capacity stress testing.
- End-to-end RAG performance optimization.

### 16.9 Overall Conclusion

The Advanced RAG project successfully demonstrated an iterative, evidence-driven approach to system improvement.

Although the retrieval quality experiments did not achieve the required 30% improvement on the held-out test dataset, they provided valuable insights into retrieval behavior, generalization, and computational trade-offs.

The final caching experiment achieved a 48.92% reduction in mean retrieval latency under the predefined primary workload, exceeding the required 30% improvement threshold while preserving retrieval quality and ranking consistency.

The resulting implementation provides a practical and reproducible optimization for academic advisory systems that receive repeated student questions.

The numerical improvement criterion of Module 4 was achieved under the documented experimental conditions.