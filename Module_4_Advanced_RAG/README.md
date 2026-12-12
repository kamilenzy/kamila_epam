\# Module 4 — Advanced RAG



\## SDU AI Academic Advisor



\*\*Author:\*\* Kamila Orynbekova  

\*\*Course:\*\* EPAM Generative AI — Tech Orda  

\*\*Module:\*\* Advanced Retrieval-Augmented Generation  

\*\*Status:\*\* Completed



\---



\## 1. Project Overview



SDU AI Academic Advisor is a Retrieval-Augmented Generation (RAG) application designed to answer student questions based on official SDU University academic regulations.



This project extends the RAG system developed in Module 3 through multiple experimental iterations focused on retrieval quality, evidence sufficiency, and computational efficiency.



The final implementation introduces exact-query LRU retrieval caching, achieving a \*\*48.92% reduction in mean retrieval latency\*\* under the predefined primary workload without degrading retrieval quality.



\## 2. Key Results



| Metric | Result |

|---|---:|

| Required improvement | 30% |

| Achieved retrieval latency reduction | \*\*48.92%\*\* |

| Retrieval speedup | 1.96× |

| High-repetition workload improvement | 78.25% |

| Retrieved ranking consistency | 100% |

| Recall@5 degradation | None |

| MRR@5 degradation | None |

| Measured retrieval operations | 4,000 |

| Paired request comparisons | 2,000 |

| Repeated runs per workload | 5 |



All five runs of the primary workload exceeded the required 30% improvement threshold.



\## 3. System Architecture



```mermaid

flowchart TD

&#x20;   A\[Student Question] --> B\[Streamlit Interface]

&#x20;   B --> C\[RAG Pipeline]

&#x20;   C --> D{Retrieval Mode}



&#x20;   D -->|Baseline| E\[Dense Retriever]

&#x20;   D -->|Advanced| F{LRU Cache}



&#x20;   F -->|Cache Miss| E

&#x20;   F -->|Cache Hit| J\[Retrieved Chunks]



&#x20;   E --> G\[Query Expansion]

&#x20;   G --> H\[MiniLM Embedding Model]

&#x20;   H --> I\[ChromaDB Vector Search]

&#x20;   I --> J



&#x20;   I -. Store Results in Advanced Mode .-> F



&#x20;   J --> K\[Context Construction]

&#x20;   K --> L\[Qwen2.5 7B via Ollama]

&#x20;   L --> M\[Citation Validation]

&#x20;   M --> N\[Answer and Retrieved Sources]

```



The advanced configuration preserves the original retrieval algorithm. Cached requests reuse previously retrieved chunks instead of repeating embedding computation and vector database search.



LLM-generated answers are not cached.



\## 4. Technology Stack



| Component | Technology |

|---|---|

| Programming language | Python |

| User interface | Streamlit |

| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |

| Embedding dimensions | 384 |

| Vector database | ChromaDB |

| Local LLM | Qwen2.5 7B |

| LLM provider | Ollama |

| Lexical retrieval | BM25 |

| Cross-encoder | ms-marco-MiniLM-L-6-v2 |

| Rank fusion | Reciprocal Rank Fusion |

| Retrieval cache | In-memory LRU |

| PDF processing | PyMuPDF |

| Evaluation | Custom automated Python scripts |



\## 5. Knowledge Base



The system uses eight official SDU University documents covering:



\- Academic policies.

\- Academic integrity.

\- Assessment policies.

\- Examination rules.

\- Credit-based education.

\- Academic performance control.

\- Artificial intelligence regulations.

\- Academic calendar.



| Parameter | Value |

|---|---:|

| PDF documents | 8 |

| Indexed chunks | 353 |

| Chunk size | 800 characters |

| Chunk overlap | 150 characters |

| Embedding dimensions | 384 |



The knowledge base is reused from Module 3 to ensure experimental consistency and avoid duplicating large files in the repository.



\## 6. Experimental Iterations



| ID | Experiment | Main outcome |

|---|---|---|

| E0 | Original dense retrieval | Established baseline performance |

| E1 | Hybrid dense and BM25 retrieval | Improved development retrieval quality |

| E2 | Cross-encoder reranking | Limited improvement with additional latency |

| E3 | Domain-aware multi-query retrieval | Improved development results but degraded test performance |

| E4 | Weighted multi-query reranking | Best development retrieval quality |

| E5 | Evidence sufficiency and abstention | Baseline ceiling effect identified during pilot evaluation |

| E6 | Exact-query LRU retrieval caching | Successfully achieved the 30% improvement target |



All experimental results, including unsuccessful approaches, are documented in the experimental report.



\## 7. Retrieval Quality Evaluation



\### Development Dataset



| Configuration | Recall@5 | MRR@5 |

|---|---:|---:|

| E0 — Baseline | 0.8400 | 0.7293 |

| E1 — Hybrid | 0.9200 | 0.8000 |

| E2 — Reranked | 0.9000 | 0.7867 |

| E3 — Multi-query | 0.9600 | 0.8933 |

| E4 — Weighted reranking | \*\*0.9800\*\* | \*\*0.9333\*\* |



\### Held-out Test Dataset



| Configuration | Recall@5 | MRR@5 |

|---|---:|---:|

| E0 — Baseline | 0.9000 | 0.7600 |

| E3 — Multi-query | 0.8200 | 0.6880 |

| E4 — Weighted reranking | \*\*0.9200\*\* | \*\*0.8133\*\* |



E4 achieved a 27.97% relative MRR@5 improvement on the development dataset and a 7.02% improvement on the held-out test dataset.



The retrieval quality experiments did not achieve the required 30% improvement on the held-out test dataset.



\## 8. Final Optimization — Retrieval Caching



The E6 experiment introduced an exact-query LRU cache.



\### Cache Configuration



| Parameter | Value |

|---|---|

| Eviction strategy | Least Recently Used |

| Capacity | 128 entries |

| Cache key | Exact question text and top-k |

| Cache invalidation | Manual |

| Answer caching | Disabled |

| Initial benchmark cache state | Empty |



\### Workload Benchmark Results



| Scenario | Repeated requests | Baseline latency | Advanced latency | Reduction |

|---|---:|---:|---:|---:|

| W0 | 0% | 9.533 ms | 9.642 ms | −1.13% |

| W1 | 20% | 9.896 ms | 7.797 ms | 21.21% |

| W2 — Primary | 50% | 11.023 ms | 5.631 ms | \*\*48.92%\*\* |

| W3 | 80% | 11.816 ms | 2.570 ms | \*\*78.25%\*\* |



W2 was designated as the primary workload before implementation and measurement.



\### Stability Across Repeated Runs



| Run | W2 latency reduction |

|---|---:|

| 1 | 48.38% |

| 2 | 43.30% |

| 3 | 52.04% |

| 4 | 46.80% |

| 5 | 53.45% |



Every measured run exceeded the required 30% threshold.



The advanced configuration preserved Recall@5, MRR@5, retrieved chunk IDs, and ranking order across all evaluated workloads.



\## 9. Application Features



The final Streamlit application provides:



\- Interactive academic advisory chat.

\- Baseline and Advanced RAG retrieval modes.

\- Local LLM answer generation.

\- Retrieved document excerpts.

\- Citation number validation.

\- Retrieval latency measurements.

\- Generation and total response time measurements.

\- Live cache hit and miss statistics.

\- Cache hit rate monitoring.

\- Manual cache clearing.

\- Retrieval-only testing without LLM generation.



\## 10. Repository Structure



```text

Module\_4\_Advanced\_RAG/

├── app.py

├── setup\_project.py

├── requirements.txt

├── README.md

├── report.md

├── e5\_protocol.md

├── e6\_protocol.md

├── baseline/

│   ├── retriever.py

│   └── rag\_pipeline.py

├── datasets/

│   ├── evaluation\_dataset.json

│   ├── abstention\_dataset.json

│   └── README.md

├── evaluation/

│   ├── evaluate.py

│   ├── metrics.py

│   ├── statistical\_analysis.py

│   ├── evaluate\_abstention.py

│   ├── abstention\_metrics.py

│   ├── response\_classifier.py

│   ├── evaluate\_cache.py

│   └── test\_cache.py

├── results/

│   └── Experimental JSON results

├── src/

│   ├── retriever.py

│   ├── advanced\_retriever.py

│   ├── reranker.py

│   ├── domain\_query\_expander.py

│   ├── multi\_query\_retriever.py

│   ├── weighted\_reranker.py

│   ├── cached\_retriever.py

│   ├── rag\_pipeline.py

│   ├── embedding\_client.py

│   ├── llm\_client.py

│   ├── vector\_store.py

│   ├── query\_expander.py

│   ├── citation\_validator.py

│   ├── pdf\_parser.py

│   ├── text\_preprocessor.py

│   ├── chunker.py

│   └── data\_ingestion.py

├── data/       # Created locally by setup\_project.py

└── chroma\_db/  # Created locally by setup\_project.py

```



\## 11. Installation and Setup



\### Prerequisites



\- Python

\- Git

\- Ollama

\- Internet access for initial model downloads

\- Sufficient RAM to run the local Qwen2.5 7B model



\### Step 1 — Clone the repository



```bash

git clone https://github.com/kamilenzy/kamila\_epam.git

cd kamila\_epam/Module\_4\_Advanced\_RAG

```



\### Step 2 — Create a virtual environment



```bash

python -m venv .venv

```



Windows PowerShell:



```powershell

.\\.venv\\Scripts\\Activate.ps1

```



Linux or macOS:



```bash

source .venv/bin/activate

```



\### Step 3 — Install dependencies



```bash

python -m pip install --upgrade pip

python -m pip install -r requirements.txt

python -m pip check

```



\### Step 4 — Initialize the knowledge base



```bash

python setup\_project.py

```



The setup script automatically:



\- Copies the knowledge base from Module 3.

\- Copies the existing ChromaDB database.

\- Verifies the eight PDF documents.

\- Verifies all 353 indexed chunks.

\- Checks that stored chunk IDs and text match the processed JSON dataset.



The setup procedure does not overwrite existing local data.



\### Step 5 — Prepare the local LLM



Install Ollama from:



https://ollama.com/



Download the required model:



```bash

ollama pull qwen2.5:7b

```



Ensure that Ollama is running.



\### Step 6 — Launch the application



```bash

python -m streamlit run app.py

```



Open the application in a browser:



http://localhost:8501



\## 12. Running Automated Evaluations



\### Cache Functional Tests



```bash

python evaluation/test\_cache.py

```



The tests verify:



\- Retrieved chunk identity.

\- Retrieved content identity.

\- Mutation isolation.

\- Top-k cache key correctness.

\- LRU eviction.

\- Cache invalidation.



\### Full Caching Benchmark



```bash

python evaluation/evaluate\_cache.py

```



This benchmark performs 4,000 measured retrieval operations across four workload scenarios.



Results are saved to:



`results/e6\_cache\_results.json`



The retrieval-only benchmark does not require Ollama or LLM answer generation.



\### Baseline Retrieval Evaluation



```bash

python evaluation/evaluate.py --method baseline --split development --top-k 5 --runs 5

```



\### Hybrid Retrieval Evaluation



```bash

python evaluation/evaluate.py --method hybrid --split development --top-k 5 --runs 5

```



\### Cross-Encoder Reranking Evaluation



```bash

python evaluation/evaluate.py --method reranked --split development --top-k 5 --runs 5

```



\### Multi-Query Retrieval Evaluation



```bash

python evaluation/evaluate.py --method multi\_query --split development --top-k 5 --runs 5

```



\### Weighted Reranking Evaluation



```bash

python evaluation/evaluate.py --method weighted\_reranked --split test --top-k 5 --runs 5

```



\### Statistical Analysis



```bash

python evaluation/statistical\_analysis.py

```



\### Abstention Baseline Pilot



```bash

python evaluation/evaluate\_abstention.py --method baseline --split development --runs 1

```



The abstention evaluation requires a running Ollama instance.



Running evaluation scripts may overwrite existing result files. Use a separate repository copy if the original submitted experimental results need to be preserved.



\## 13. Demonstrating the Cache



1\. Launch the Streamlit application.

2\. Select Advanced RAG.

3\. Clear the retrieval cache.

4\. Enter the question: `What is an FX grade?`

5\. Click Run Retrieval Test.

6\. Observe the cache miss and retrieval latency.

7\. Repeat the same retrieval test.

8\. Observe the cache hit and reduced retrieval latency.

9\. Switch to Baseline RAG for comparison.

10\. Submit a question through the chat interface to demonstrate the complete RAG pipeline.



The retrieval-only test isolates retrieval performance from LLM generation latency.



\## 14. Experimental Documentation



| Resource | Description |

|---|---|

| \[Experimental Report](report.md) | Complete experimental methodology, results, and conclusions |

| \[Evaluation Dataset](datasets/evaluation\_dataset.json) | Retrieval evaluation questions and relevance annotations |

| \[Abstention Dataset](datasets/abstention\_dataset.json) | Answerable and unanswerable evaluation questions |

| \[E5 Protocol](e5\_protocol.md) | Evidence sufficiency and abstention experimental protocol |

| \[E6 Protocol](e6\_protocol.md) | Caching experimental protocol defined before measurement |

| \[E6 Benchmark Results](results/e6\_cache\_results.json) | Complete raw caching measurements |

| \[Statistical Analysis](results/statistical\_analysis.json) | Paired bootstrap analysis of retrieval quality |



\## 15. Reproducibility



The project setup and cache functional tests were successfully verified using a freshly cloned copy of the GitHub repository.



The verification confirmed:



\- Successful automatic knowledge base setup.

\- Eight available PDF documents.

\- 353 matching JSON and vector database chunks.

\- Identical chunk IDs and text.

\- Successful execution of all cache functional tests.



The existing Python virtual environment was reused during verification. A complete dependency installation in a new environment was not independently tested.



\## 16. Limitations



\- Synthetic workloads do not represent measured production traffic.

\- Exact-query caching benefits identical requests only.

\- Cache invalidation is manual.

\- Concurrent workloads were not evaluated.

\- Frequent cache eviction was not evaluated in the performance benchmark.

\- Retrieval quality annotations were prepared with AI assistance and were not independently validated.

\- Retrieval quality improvements did not fully generalize to the held-out test dataset.

\- Citation number validation does not guarantee semantic correctness.

\- Retrieval latency reduction does not imply an equivalent reduction in total RAG response time.



\## 17. Conclusion



This project demonstrates an iterative and evidence-driven approach to Advanced RAG optimization.



Multiple retrieval enhancement techniques were implemented and evaluated. Their benefits, limitations, and generalization challenges were documented transparently.



The final exact-query LRU caching optimization achieved a \*\*48.92% reduction in mean retrieval latency\*\*, exceeding the required 30% improvement threshold under the predefined primary workload.



Retrieval quality and ranking consistency were fully preserved.



The final implementation provides a practical optimization for academic advisory systems that receive repeated student questions.



\---



\*\*Developed by Kamila Orynbekova\*\*



EPAM Generative AI — Tech Orda, 2026

