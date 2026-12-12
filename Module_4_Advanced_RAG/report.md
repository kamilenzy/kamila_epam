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



Pending.



\## 11. Advanced RAG Implementation



Pending.



\## 12. Comparative Evaluation Results



Pending.



\## 13. Error Analysis



Pending.



\## 14. Conclusions and Lessons Learned



Pending.

