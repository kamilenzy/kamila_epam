# Evaluation dataset — SDU AI Academic Advisor

Draft v0.1, AI-assisted annotation, pending human review.

60 English questions: 30 development and 30 test; five per category per split. 50 answerable and 10 out-of-scope questions. Source: the 353 chunks in data/processed/chunks.json. Labels are provisional evidence chunk IDs, not an exhaustive relevance judgment. Review all relevant overlapping chunks and cross-document evidence before freezing the dataset. Related question families may occur within a split; check for cross-split leakage before evaluation. The final category currently contains out-of-scope questions only.

Recall@5 and MRR@5 are computed on answerable questions only. Out-of-scope cases are separate diagnostics; retrieval alone cannot establish correct abstention. Freeze labels and splits before running baseline; tune on development only. Report test results after configuration selection. Do not treat this draft as independently human-validated ground truth.
