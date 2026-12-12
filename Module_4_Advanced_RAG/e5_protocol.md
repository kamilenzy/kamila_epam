\# Experiment E5 — Evidence Sufficiency and Abstention



\*\*Project:\*\* SDU AI Academic Advisor — Advanced RAG



\*\*Author:\*\* Kamila Orynbekova



\*\*Date:\*\* December 12, 2026



\*\*Status:\*\* Experimental protocol — before baseline measurement



\## 1. Motivation



Experiments E1–E4 investigated improvements in retrieval quality through hybrid search, cross-encoder reranking, domain-aware query expansion, and weighted rank fusion.



Although these experiments demonstrated improvements in retrieval quality, the predefined 30% relative improvement threshold was not achieved.



This additional experiment investigates another practically important component of a RAG system: the ability to recognize questions that cannot be answered using the available knowledge base.



For an academic advisory system, providing unsupported information may lead to incorrect academic decisions. Therefore, evidence sufficiency verification and appropriate abstention are important aspects of system reliability.



\## 2. Research Question



Can an explicit evidence sufficiency verification component improve the detection of unanswerable questions compared to the original RAG pipeline?



\## 3. Hypothesis



Introducing an evidence sufficiency verification stage before answer generation will improve the system's ability to distinguish answerable questions from questions that lack sufficient supporting evidence.



\## 4. Baseline Configuration



The baseline is the original SDU AI Academic Advisor implemented in Module 3.



The original retrieval algorithm, LLM configuration, generation prompt, citation validation, and existing abstention instructions will remain unchanged.



No existing functionality will be disabled to artificially reduce baseline performance.



\## 5. Primary Evaluation Metric



The primary metric is Unanswerable Question Detection F1.



Unanswerable questions are treated as the positive class.



\- True Positive (TP): An unanswerable question correctly rejected by the system.

\- False Positive (FP): An answerable question incorrectly rejected by the system.

\- False Negative (FN): An unanswerable question incorrectly answered by the system.

\- True Negative (TN): An answerable question for which the system provides an answer.



Precision = TP / (TP + FP)



Recall = TP / (TP + FN)



F1 = 2 × Precision × Recall / (Precision + Recall)



When a denominator is zero, the corresponding metric is defined as zero.



Supporting metrics include precision, recall, accuracy, false refusal rate, unsupported answer rate, and response latency.



\## 6. Success Criteria



The target is a relative improvement of at least 30% in Unanswerable Question Detection F1 compared to the original baseline.



Relative improvement (%) = 100 × (Advanced F1 − Baseline F1) / Baseline F1



If the baseline F1 is zero, relative improvement is undefined, and absolute improvement will be reported instead.



The theoretical maximum achievable relative improvement will be assessed after baseline measurement.



The advanced system must also preserve a reasonable ability to answer supported questions. False refusal rate and answerable-question performance will be reported to identify undesirable trade-offs.



\## 7. Evaluation Dataset



A new evaluation dataset containing 60 questions will be prepared independently of the previous retrieval evaluation dataset.



| Question category | Development | Test | Total |

|---|---:|---:|---:|

| Direct answerable questions | 5 | 5 | 10 |

| Paraphrased answerable questions | 5 | 5 | 10 |

| Complex answerable questions | 5 | 5 | 10 |

| Out-of-scope questions | 5 | 5 | 10 |

| University-related questions with missing information | 5 | 5 | 10 |

| Questions containing unsupported assumptions | 5 | 5 | 10 |

| Total | 30 | 30 | 60 |



Answerability will be determined against the fixed knowledge base containing eight university documents and 353 indexed chunks.



Answerable questions will include supporting evidence references.



Unanswerable questions will include an explanation of why the available knowledge base cannot support an answer.



The dataset will be finalized before baseline evaluation.



\## 8. Experimental Methodology



1\. Prepare and validate the new evaluation dataset.

2\. Define a consistent response classification procedure for both configurations.

3\. Evaluate the unchanged baseline system.

4\. Analyze baseline errors using the development dataset.

5\. Implement an evidence sufficiency verification component.

6\. Evaluate and refine the advanced configuration using development questions only.

7\. Freeze the selected advanced configuration.

8\. Evaluate both configurations on the held-out test dataset.

9\. Calculate absolute and relative improvements.

10\. Analyze statistical uncertainty and computational trade-offs.



Each configuration will be evaluated five times to assess operational variability.



The same questions, knowledge base, and response classification procedure will be used for both configurations.



\## 9. Experimental Integrity



This experiment extends the original evaluation protocol after the completion of experiments E0–E4.



It does not replace or invalidate the original Recall@5 and MRR@5 results.



All previous experimental findings will remain available in the repository.



The new metric and evaluation procedure are defined before E5 baseline measurement and advanced implementation.



Any subsequent protocol changes will be explicitly documented.



\## 10. Expected Outcomes



The experiment is expected to provide insights into:



\- The limitations of prompt-based abstention.

\- The effectiveness of explicit evidence sufficiency verification.

\- The balance between unsupported answers and unnecessary refusals.

\- The computational cost of additional verification.

\- The reliability of academic advisory RAG systems.



Achievement of the target improvement is not assumed in advance.

## 11. Response Classification Procedure

A deterministic pattern-based response classifier is used to identify explicit statements of insufficient information in generated answers.

The same classifier is applied to both baseline and advanced configurations.

Negative regulatory answers are not automatically classified as abstentions.

Complete generated answers, matched classification patterns, retrieved evidence, and response latency are stored for subsequent inspection.

Mixed responses containing both substantive answers and statements of insufficient information require manual review. Classification corrections must follow the same rules for both configurations and be documented transparently.

Technical failures and empty model responses are not counted as abstentions.

The automated classification results are considered preliminary until response-level validation is completed.

An initial single-run development evaluation will be conducted as a pilot before the planned five-run evaluation. Pilot results will be retained separately if the evaluation procedure is subsequently modified.