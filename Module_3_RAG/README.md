
# 🎓 SDU AI Academic Advisor

**A Retrieval-Augmented Generation (RAG) application for university academic advising.**

| Project Information | Details |
|---|---|
| Author | Kamila Orynbekova |
| Course | Generative AI — EPAM / Tech Orda |
| Module | Module 3 — Retrieval-Augmented Generation |
| Institution | SDU University |
| Status | Implemented and tested prototype |

## 1. Project Overview

SDU AI Academic Advisor is an intelligent question-answering application based on Retrieval-Augmented Generation (RAG).

The system helps university students, academic advisors, faculty members, and administrative staff access information about university academic policies, procedures, and regulations through natural language queries.

Traditional large language models may provide inaccurate or outdated information about institution-specific academic rules. This project addresses this limitation by combining a locally deployed large language model with a dedicated knowledge base of real SDU University regulations.

The application retrieves relevant document excerpts, generates context-grounded answers, and provides transparent source references through an interactive web interface.

## 2. Project Objectives

- Provide context-aware answers to academic questions.
- Retrieve relevant information from university regulations.
- Reduce hallucinations through document-grounded generation.
- Provide transparent and verifiable source references.
- Implement a complete end-to-end RAG pipeline.
- Evaluate retrieval effectiveness, answer quality, and response latency.
- Investigate query expansion, prompt engineering, and adaptive retrieval.
- Demonstrate a locally operated RAG architecture without requiring a paid LLM API.
- Support project reproducibility by providing source documents, processed data, and a populated vector database.

## 3. Target Audience

- University students.
- Prospective students.
- Academic advisors.
- Faculty members.
- Academic administration staff.

## 4. Knowledge Base

Unlike the initial project concept, which proposed synthetic academic policies, the implemented system uses real SDU University regulatory documents in English.

### 4.1. Source Documents

The source dataset contains eight PDF documents.

| Document | Indexed Chunks |
|---|---:|
| Academic Integrity Policy | 28 |
| Academic Policy | 34 |
| Assessment Policy | 61 |
| Offline Examination Rules for Students | 8 |
| Regulation on the Credit System-Based Teaching Process | 112 |
| Regulations for Conducting Types of Academic Performance Control of Students | 92 |
| Regulations on the Use of Artificial Intelligence Tools in Academic Activities | 18 |
| Academic Calendar 2026–2027 | 0 |
| **Total** | **353** |

Seven documents are represented in the current vector index.

The Academic Calendar 2026–2027 is included in the source dataset but is not represented in the current vector index. OCR support is not implemented in the current version.

### 4.2. Knowledge Base Statistics

| Metric | Value |
|---|---:|
| Source PDF documents | 8 |
| Indexed documents | 7 |
| Indexed pages | 102 |
| Original extracted characters | 238,133 |
| Preprocessed characters | 198,602 |
| Indexed chunks | 353 |
| Target chunk size | 800 characters |
| Target chunk overlap | 150 characters |
| Embedding dimensions | 384 |

Text preprocessing reduced the extracted character count by approximately 16.6%.

### 4.3. Document Metadata

Each indexed chunk contains:

- Unique chunk identifier.
- Source document filename.
- Page number.
- Chunk index.
- Extracted text.
- Vector embedding.

Document metadata and page references allow users to inspect the retrieved evidence.

### 4.4. Data Privacy and Distribution

The application does not access student records or university information systems.

Document processing, embedding generation, vector search, and LLM inference are performed locally.

The repository is designed to include the original regulatory PDFs, processed JSON files, and populated ChromaDB vector database to support reproducibility.

The documents are used for educational and research purposes. Public distribution of university documents is subject to applicable authorization and institutional requirements.

The application does not require external LLM API credentials.

### 4.5. Dataset Artifacts

| Artifact | Location |
|---|---|
| Original PDF documents | `data/regulations/` |
| Preprocessed documents | `data/processed/cleaned_documents.json` |
| Generated text chunks | `data/processed/chunks.json` |
| Persistent vector database | `chroma_db/` |

The populated vector database allows the application to be launched without repeating the entire ingestion process, provided that the stored database is compatible with the installed software versions.

## 5. System Architecture

The system consists of two interconnected pipelines: data ingestion and question answering.

### 5.1. Data Ingestion Pipeline

1. Load academic regulation PDFs.
2. Extract text using PyMuPDF.
3. Normalize whitespace and remove redundant formatting.
4. Split text into overlapping chunks.
5. Generate normalized vector embeddings.
6. Store embeddings, text, and metadata in ChromaDB.
7. Validate the number of indexed chunks.

```mermaid
flowchart TD
    A[SDU Regulation PDFs] --> B[PDF Text Extraction]
    B --> C[Text Preprocessing]
    C --> D[Text Chunking]
    D --> E[Embedding Generation]
    E --> F[(Persistent ChromaDB)]
```

### 5.2. Question-Answering Pipeline

1. Receive a natural language question.
2. Expand the query using domain-specific terminology.
3. Generate the query embedding.
4. Select the retrieval depth.
5. Search the vector database using cosine similarity.
6. Filter candidate chunks.
7. Construct the augmented prompt.
8. Generate an answer using the local LLM.
9. Validate citation numbers.
10. Display the answer, retrieved sources, and performance metrics.

```mermaid
flowchart TD
    A[Student Question] --> B[Streamlit Interface]
    B --> C[Query Expansion]
    C --> D[Query Embedding]
    D --> E[Vector Similarity Search]
    F[(ChromaDB)] --> E
    G[Adaptive Top-K Selection] --> E
    B --> G
    E --> H[Candidate Filtering]
    H --> I[Retrieved Context]
    I --> J[Prompt Construction]
    B --> J
    J --> K[Ollama Qwen2.5 7B]
    K --> L[Citation Validation]
    L --> M[Answer and Sources]
    M --> N[Streamlit Display]
```

## 6. Technical Specifications

| Component | Technology |
|---|---|
| Operating system | Windows |
| Programming language | Python 3.12.10 |
| PDF processing | PyMuPDF |
| Embedding library | Sentence Transformers |
| Embedding model | all-MiniLM-L6-v2 |
| Embedding dimensions | 384 |
| Vector database | ChromaDB |
| Database storage | Persistent local storage |
| Similarity metric | Cosine similarity |
| Query expansion | Rule-based terminology mapping |
| Retrieval strategy | Adaptive Top-K |
| LLM | Qwen2.5:7B |
| LLM provider | Ollama |
| LLM communication | Local HTTP API |
| User interface | Streamlit |
| Source data format | PDF |
| Intermediate data format | JSON |
| Version control | Git and GitHub |
| Development environment | Visual Studio Code |

### 6.1. Software Dependencies

The following direct dependency versions were used during development and testing.

| Library | Version |
|---|---|
| PyMuPDF | 2.2 |
| Sentence Transformers | 6.3.0 |
| ChromaDB | 1.5.9 |
| Streamlit | 1.67.0 |
| Requests | 2.34.2 |

The dependency versions are specified in `requirements.txt`.

Dependency compatibility was checked using:

```powershell
python -m pip check
```

Result:

```text
No broken requirements found.
```

Python source files were also checked using:

```powershell
python -m compileall src app.py
```

No syntax errors were reported.

### 6.2. Hardware Configuration

The prototype was developed and tested using the following hardware:

| Component | Specification |
|---|---|
| Processor | Intel Core Ultra 7 155H |
| RAM | 16 GB |
| Graphics | Intel Arc integrated graphics |
| Operating system | Windows |

The embedding model is configured to run on the CPU.

### 6.3. LLM Configuration

| Parameter | Value |
|---|---|
| Model | qwen2.5:7b |
| Temperature | 0.1 |
| Context window | 4096 tokens |
| Maximum generated tokens | 512 |
| API endpoint | http://localhost:11434/api/chat |
| HTTP request timeout | 180 seconds |

The LLM client is implemented as a separate component to support future integration with alternative model providers.

No external LLM API key is required for the current implementation.

## 7. Retrieval and Generation Optimization

### 7.1. Query Expansion

Student questions may contain terminology that differs from the formal language used in university regulations.

A rule-based query expansion component adds relevant domain-specific terms before generating the query embedding.

Examples:

| Original Term | Expanded Terminology |
|---|---|
| ChatGPT | Artificial intelligence tools, permitted and prohibited use |
| AI | Artificial intelligence tools, permitted and prohibited use |
| Grammar | Text editing |
| Assignment | Academic work |
| Cheating | Academic integrity violation |
| Expelled | Expulsion dismissal |
| Retake | Intermediate certification retake |
| Missed exam | Absence from final assessment |
| Sick | Illness medical certificate |
| Late | Late arrival for examination |
| Minor | Additional educational program |
| Major | Main educational program |

This approach improved retrieval for questions involving AI-assisted academic work.

### 7.2. Candidate Filtering

The retriever initially retrieves up to four times the requested number of chunks.

A heuristic filtering mechanism removes selected non-informative fragments, including table-of-contents fragments and certain document cover-page fragments.

The remaining candidates retain their original vector similarity ranking.

### 7.3. Adaptive Top-K

The final system uses a rule-based retrieval depth:

- Top-K = 3 for general academic questions.
- Top-K = 5 for questions containing AI-related terminology.

The purpose is to provide additional context for AI-related questions while limiting unnecessary context for other questions.

This is a domain-specific heuristic rather than a general-purpose query complexity classifier.

### 7.4. Prompt Engineering

Several prompt configurations were tested during development.

The prompt engineering approach combines explicit instructions with domain-specific guidance inspired by Directional Stimulus Prompting (DSP).

The final prompt instructs the LLM to:

- Answer in English.
- Use only retrieved university regulations.
- Provide direct and concise answers.
- Preserve numerical boundaries and regulatory terminology.
- Include relevant conditions, deadlines, and exceptions.
- Distinguish mandatory requirements, permissions, and prohibitions.
- Acknowledge ambiguous or insufficient information.
- Cite supporting context fragments.
- Avoid unrelated information and fabricated references.

Retrieved documents are treated as reference data rather than instructions.

### 7.5. Citation Validation

A dedicated citation validator:

- Detects individual and grouped numerical citations.
- Checks whether cited numbers correspond to retrieved fragments.
- Identifies invalid citation numbers.
- Removes certain redundant reference sections.
- Returns citation validation results to the user interface.

Citation validation checks numerical reference validity only. It does not establish semantic correctness or factual support.

## 8. User Interface

The Streamlit application provides:

- Natural language question input.
- AI-generated academic answers.
- Session-based chat history.
- Expandable retrieved document excerpts.
- Document names and page numbers.
- Cosine similarity scores.
- Cited and not-cited source indicators.
- Citation validation results.
- Retrieval and generation latency metrics.
- Dynamic knowledge base statistics.
- Example questions.
- Clear Chat functionality.
- Informational disclaimers.

The interface uses a light academic theme and is configured for local access.

Chat history is maintained for display purposes. Each question is processed independently by the RAG pipeline.

### 8.1. Knowledge Base Dashboard

The sidebar displays dynamic statistics retrieved directly from ChromaDB:

- Indexed documents.
- Indexed pages.
- Indexed chunks.

### 8.2. Source Transparency

Each retrieved source includes:

- Source identifier.
- Original document filename.
- Page number.
- Similarity score.
- Citation status.
- Original document excerpt.

Users can expand individual sources to inspect the evidence supporting generated answers.

### 8.3. Performance Monitoring

For each generated response, the application displays:

- Retrieval time.
- LLM generation time.
- Total response time.

These metrics help identify performance bottlenecks in the RAG pipeline.

## 9. Functional Requirements

| ID | Requirement | Status |
|---|---|---|
| FR-01 | Load academic policy documents | Implemented |
| FR-02 | Split documents into searchable chunks | Implemented |
| FR-03 | Generate vector embeddings | Implemented |
| FR-04 | Store embeddings and metadata persistently | Implemented |
| FR-05 | Accept natural language questions | Implemented |
| FR-06 | Retrieve relevant document fragments | Implemented |
| FR-07 | Construct augmented prompts | Implemented |
| FR-08 | Generate answers using an LLM | Implemented |
| FR-09 | Display answers and source references | Implemented |
| FR-10 | Indicate insufficient information | Implemented and tested |
| FR-11 | Display document similarity scores | Implemented |
| FR-12 | Validate citation numbers | Implemented |
| FR-13 | Maintain session-based chat history | Implemented |
| FR-14 | Display performance metrics | Implemented |
| FR-15 | Display dynamic database statistics | Implemented |
| FR-16 | Compare RAG configurations | Evaluated |
| FR-17 | Compare RAG and non-RAG answers | Future evaluation |

## 10. Non-Functional Requirements

- **Usability:** Interactive web interface with example questions and transparent sources.
- **Modularity:** Separate components for extraction, preprocessing, embeddings, retrieval, generation, and validation.
- **Reproducibility:** Documented installation and execution procedures, pinned direct dependencies, source dataset, processed artifacts, and populated vector database.
- **Security:** Local application access and exclusion of sensitive configuration files from Git.
- **Privacy:** Local processing of academic documents without sending them to an external LLM provider.
- **Transparency:** Source excerpts, page numbers, citation indicators, and similarity scores.
- **Maintainability:** Support for re-indexing the knowledge base when documents change.
- **Cost efficiency:** Local models and open-source software components without paid LLM API requests.

## 11. Experimental Evaluation

The system was evaluated through three main stages:

1. Baseline RAG evaluation.
2. Retrieval and prompt optimization.
3. Evaluation using previously unseen questions.

The evaluation considered:

- Retrieval effectiveness.
- Answer correctness.
- Completeness of regulatory information.
- Source attribution.
- Faithfulness to retrieved context.
- Handling of ambiguous questions.
- Ability to reject unsupported questions.
- Response latency.

### 11.1. Baseline Evaluation

Eight questions were used to investigate:

- Academic grades.
- Examination procedures.
- Medical absence.
- AI-assisted academic work.
- Academic integrity violations.
- Major and Minor programs.
- Ambiguous numerical boundaries.
- Questions outside the knowledge base.

The baseline configuration used semantic retrieval with Top-K = 3.

| Metric | Result |
|---|---:|
| Test questions | 8 |
| In-scope questions | 7 |
| Successful pipeline executions | 8/8 |
| Provisional page-level Hit Rate@3 | 85.7% |
| Average retrieval time | 0.30 s |
| Average generation time | 35.27 s |
| Average total response time | 35.57 s |

The baseline experiments revealed incomplete answers, retrieval failures, and difficulties interpreting regulatory exceptions.

### 11.2. Retrieval Optimization Experiment

The optimized experimental configuration introduced query expansion, candidate filtering, Top-K = 5, and revised prompts.

| Metric | Baseline | Optimized |
|---|---:|---:|
| Test questions | 8 | 8 |
| Provisional page-level Hit Rate@3 | 85.7% | 100% |
| Average total response time | 35.57 s | 47.39 s |

The optimized configuration improved the observed retrieval hit rate but increased average response latency by approximately 33.2%.

Hit Rate@3 represents the proportion of in-scope questions for which at least one relevant source page was identified among the first three retrieved results.

The improvement corresponds to an increase from six to seven successfully retrieved in-scope questions.

These results were obtained on a small development question set. Query expansion rules were developed using observations from that set, so the results should not be interpreted as independent generalization performance.

The final configuration subsequently introduced adaptive Top-K, additional prompt revisions, and citation validation.

### 11.3. Retrieval Improvement Example

One of the baseline questions was:

> Can I use ChatGPT to improve the grammar of my assignment?

The baseline semantic retrieval configuration failed to retrieve the relevant AI regulation within the first three results.

The query expansion component introduced terminology such as:

- Artificial intelligence tools.
- Text editing.
- Academic work.
- Permitted and prohibited use.

After query expansion and candidate filtering, relevant fragments from the university AI regulations appeared among the highest-ranked results.

This experiment demonstrated the importance of aligning student terminology with the formal vocabulary used in institutional documents.

However, successful retrieval did not always result in complete answers. Some generated responses omitted mandatory disclosure requirements or relevant restrictions.

### 11.4. Unseen Questions Evaluation

Five additional questions were evaluated after the main RAG configuration was finalized.

| Category | Manual Quality Score | Response Time |
|---|---:|---:|
| Academic Integrity | 85% | 34.20 s |
| Credit System | 75% | 20.29 s |
| AI Regulations | 80% | 45.36 s |
| Examination Rules | 85% | 24.62 s |
| Out-of-Scope | 100% | 15.85 s |
| **Mean** | **85%** | **28.06 s** |

The unseen evaluation included the following questions:

1. Can I appeal a decision regarding an academic integrity violation, and what is the deadline?
2. What is the minimum and maximum number of ECTS credits a student can take in one semester?
3. What sanctions can be applied to a student for the unethical use of artificial intelligence?
4. Am I allowed to use my mobile phone or smartwatch during an offline examination?
5. What is the monthly cost of living in the SDU University dormitory?

### 11.5. Performance Results

| Metric | Result |
|---|---:|
| Successful executions | 5/5 |
| Mean manual quality score | 85% |
| Average retrieval time | 0.58 s |
| Average generation time | 27.48 s |
| Average total response time | 28.06 s |
| Minimum response time | 15.85 s |
| Maximum response time | 45.36 s |
| Invalid citation numbers detected | 0 |

Approximately 98% of response time was associated with LLM generation.

This indicates that local LLM inference was the primary performance bottleneck rather than vector similarity search.

The reported quality score is an arithmetic mean of question-specific manual evaluation scores. It is not a statistically validated accuracy metric.

The experiments were conducted on a small question set with one recorded execution per evaluation configuration. Response latency and answer quality may vary between runs.

A controlled comparison against non-RAG LLM responses remains future work.

## 12. Hallucination Mitigation

The system implements several mechanisms intended to reduce unsupported generation:

- Document-grounded prompts.
- Domain-specific query expansion.
- Context filtering.
- Adaptive retrieval depth.
- Low generation temperature.
- Explicit insufficient-information instructions.
- Numerical citation validation.
- Display of original document excerpts.
- User-facing verification disclaimers.

During evaluation, the system successfully declined to invent information about parking fees and dormitory accommodation costs when the retrieved context did not contain the requested information.

The system was also tested on a question involving an ambiguous numerical boundary in Pass/No Pass grading regulations.

Earlier prompt configurations generated unsupported interpretations. The revised prompt improved the handling of this ambiguity by acknowledging that the retrieved regulatory wording did not explicitly resolve the exact boundary.

However, these mechanisms do not eliminate hallucinations or guarantee complete answers.

## 13. Repository Structure

```text
Module_3_RAG/
├── .streamlit/
│   └── config.toml
├── data/
│   ├── regulations/
│   │   └── Academic regulation PDFs
│   └── processed/
│       ├── cleaned_documents.json
│       └── chunks.json
├── chroma_db/
│   ├── chroma.sqlite3
│   └── Vector index files
├── src/
│   ├── pdf_parser.py
│   ├── text_preprocessor.py
│   ├── chunker.py
│   ├── embedding_client.py
│   ├── vector_store.py
│   ├── data_ingestion.py
│   ├── query_expander.py
│   ├── retriever.py
│   ├── llm_client.py
│   ├── rag_pipeline.py
│   └── citation_validator.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

The source PDFs, processed JSON files, and populated vector database are prepared for inclusion in the repository to support reproducibility.

The virtual environment, Python cache files, local model weights, and sensitive configuration files are excluded from version control.

### 13.1. Source Code Components

| File | Responsibility |
|---|---|
| `pdf_parser.py` | Extract text from PDF documents |
| `text_preprocessor.py` | Normalize and clean extracted text |
| `chunker.py` | Generate overlapping text chunks |
| `embedding_client.py` | Generate document and query embeddings |
| `vector_store.py` | Manage persistent ChromaDB storage |
| `data_ingestion.py` | Execute the complete ingestion pipeline |
| `query_expander.py` | Expand queries using domain-specific terminology |
| `retriever.py` | Perform semantic retrieval and candidate filtering |
| `llm_client.py` | Communicate with the local Ollama API |
| `rag_pipeline.py` | Integrate retrieval, prompting, and generation |
| `citation_validator.py` | Validate numerical citations |
| `app.py` | Provide the Streamlit user interface |

## 14. Installation and Execution

### 14.1. Prerequisites

- Python 3.12.
- Git.
- Ollama.
- Sufficient RAM to execute a local 7B language model.
- Internet access for the initial installation of dependencies and model downloads.

The prototype was developed and tested on a Windows computer with an Intel Core Ultra 7 processor and 16 GB RAM.

### 14.2. Clone the Repository

```powershell
git clone https://github.com/kamilenzy/kamila_epam.git
cd kamila_epam
cd Module_3_RAG
```

### 14.3. Create a Virtual Environment

```powershell
python -m venv .venv
```

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Then activate the environment again.

### 14.4. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

Verify dependency compatibility:

```powershell
python -m pip check
```

### 14.5. Prepare Source Documents

The original academic regulation PDFs are located in:

```text
data/regulations/
```

The processed documents and text chunks are located in:

```text
data/processed/
```

The populated vector database is located in:

```text
chroma_db/
```

When these artifacts are available, the existing vector database can be used directly or rebuilt using the data ingestion pipeline.

If the source directory does not exist, create it using:

```powershell
New-Item -ItemType Directory -Force data/regulations
```

Place authorized academic regulation PDFs in this directory before running the ingestion pipeline.

### 14.6. Prepare the Local LLM

Install Ollama from:

https://ollama.com/

Download the model:

```powershell
ollama pull qwen2.5:7b
```

Verify the installation:

```powershell
ollama list
```

Ensure that the Ollama service is running before starting the application.

If necessary, start the Ollama service:

```powershell
ollama serve
```

This command is not required if Ollama is already running.

### 14.7. Build or Rebuild the Knowledge Base

If the populated vector database is available and compatible, this step may be skipped.

To rebuild the knowledge base from the source documents, run:

```powershell
python src/data_ingestion.py
```

This command performs:

- PDF extraction.
- Text preprocessing.
- Chunk generation.
- Embedding generation.
- Vector database population.

The embedding model may be downloaded automatically during its first execution.

The ingestion pipeline rebuilds the vector collection from the available source documents.

Expected knowledge base statistics for the original dataset:

```text
Indexed documents: 7
Indexed pages: 102
Indexed chunks: 353
Embedding dimensions: 384
```

### 14.8. Test the RAG Pipeline

```powershell
python src/rag_pipeline.py
```

Example question:

```text
What happens if I receive an FX grade?
```

The terminal output includes:

- Generated answer.
- Retrieved source documents.
- Page references.
- Similarity scores.
- Citation validation results.
- Performance metrics.

### 14.9. Launch the Web Application

```powershell
python -m streamlit run app.py
```

Open the application in a browser:

http://localhost:8501

The application is configured for local access.

### 14.10. Stop the Application

Press:

```text
Ctrl + C
```

in the terminal running Streamlit.

### 14.11. Quick Start

After installing Python, Git, and Ollama:

```powershell
git clone https://github.com/kamilenzy/kamila_epam.git
cd kamila_epam
cd Module_3_RAG

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt

ollama pull qwen2.5:7b

python -m streamlit run app.py
```

The quick-start procedure assumes that the populated vector database is available in the repository.

Otherwise, execute the ingestion pipeline before launching Streamlit:

```powershell
python src/data_ingestion.py
```

## 15. Example Questions

### Academic Policies

- What happens if I receive an FX grade?
- What should I do if I miss my final exam due to illness?
- What happens if I receive an AW grade three times?

### Credit System

- What is the difference between a Major and a Minor?
- What is the minimum and maximum number of ECTS credits a student can take in one semester?
- What happens if I receive exactly 50 points in a Pass/No Pass course?

### Examination Rules

- What happens if I am 25 minutes late for an exam?
- Am I allowed to use my mobile phone or smartwatch during an offline examination?

### Academic Integrity

- Can I appeal a decision regarding an academic integrity violation, and what is the deadline?
- What happens if I receive an AW grade three times?

### Artificial Intelligence

- Can I use ChatGPT to improve the grammar of my assignment?
- What sanctions can be applied to a student for the unethical use of artificial intelligence?

### Out-of-Scope Questions

- How much does parking cost at SDU University?
- What is the monthly cost of living in the SDU University dormitory?

## 16. Limitations

- The knowledge base contains only seven indexed regulatory documents.
- The Academic Calendar is not represented in the current vector index.
- The system does not currently implement OCR for image-based PDFs.
- Extracted text may contain redundant line breaks, headers, and footers.
- Character-based chunking may split important regulatory conditions across fragments.
- The embedding model is primarily intended for English-language text.
- Query expansion relies on a manually defined terminology dictionary.
- Adaptive Top-K relies on a domain-specific rule.
- Relevant information may not always appear among the retrieved fragments.
- The retriever may return unrelated fragments for out-of-scope questions.
- The LLM may omit important conditions, exceptions, and deadlines.
- The LLM may misinterpret mandatory requirements or generate unsupported statements.
- Citation validation does not verify semantic support or detect every reference format.
- Chat history is not used as conversational context for subsequent questions.
- Local LLM generation may require several dozen seconds.
- Evaluation results are based on a small manually assessed question set.
- A controlled RAG versus non-RAG experiment has not yet been conducted.
- Some regulatory documents contain ambiguous or inconsistent wording.
- The English versions of regulatory documents may not be authoritative in cases of discrepancies with the original versions.
- Installation and execution have been tested in the development environment but have not yet been independently verified on another computer.
- The system does not replace official academic advising or administrative decisions.

## 17. Future Improvements

- OCR support for image-based documents.
- Indexing of the Academic Calendar.
- Improved PDF layout and table extraction.
- Header and footer removal.
- Section-aware and token-aware chunking.
- Hybrid semantic and keyword retrieval.
- Cross-encoder reranking.
- Improved adaptive retrieval strategies.
- Semantic citation verification.
- Automated evaluation using a larger independent benchmark.
- Controlled RAG versus non-RAG evaluation.
- Multilingual support for English, Kazakh, and Russian.
- Conversational context management.
- Document version tracking and automated updates.
- Improved generation speed.
- Integration with authorized university information services.

## 18. Module 3 Deliverables

| Step | Deliverable | Status |
|---|---|---|
| 1 | Project description and design | Completed |
| 2 | Representative source dataset | 8 PDF documents |
| 3 | Local vector database | ChromaDB configured |
| 4 | Embedding client | Implemented |
| 5 | Populated searchable vector database | 353 indexed chunks |
| 6 | LLM client | Ollama integration implemented |
| 7 | User interface | Streamlit implemented |
| 8 | Integrated RAG workflow | Implemented and tested |
| 9 | Demonstration video | Pending |

### 18.1. Additional Project Artifacts

- PDF extraction module.
- Text preprocessing module.
- Processed JSON dataset.
- Generated text chunks.
- Persistent vector database.
- Query expansion module.
- Adaptive retrieval strategy.
- Citation validation module.
- Experimental evaluation results.
- Dependency configuration.
- Installation and execution documentation.
- Streamlit theme configuration.

## 19. Demonstration Video

The demonstration video will present:

- Project overview.
- Knowledge base structure.
- Embedding generation.
- Local vector database.
- Data ingestion pipeline.
- LLM integration.
- Streamlit interface.
- Complete RAG workflow.
- Example questions and generated answers.
- Retrieved sources and citation validation.
- Performance metrics.
- Handling of questions outside the knowledge base.

**Video link:** [Watch the SDU AI Academic Advisor demonstration](https://drive.google.com/file/d/1wAHhuUF42lDr3m-8xsnrwzPwGoKRhoLF/view?usp=sharing).

## 20. Conclusion

SDU AI Academic Advisor demonstrates the practical implementation of a complete Retrieval-Augmented Generation pipeline using real university regulatory documents, local embeddings, persistent vector storage, a locally deployed language model, and an interactive web interface.

The project integrates document extraction, preprocessing, chunking, embedding generation, semantic retrieval, query expansion, prompt engineering, adaptive retrieval, citation validation, and user interface development.

The experimental results demonstrate the potential of document-grounded generation for institution-specific academic advising while highlighting the importance of retrieval quality, regulatory interpretation, citation transparency, and human verification.

The final prototype achieved a mean manual quality score of 85% across five previously unseen evaluation questions, with an average response time of 28.06 seconds.

The application is an educational prototype and should not be treated as an official university decision-making system.

---

**Developed by Kamila Orynbekova**

Generative AI — EPAM / Tech Orda

Module 3 — Retrieval-Augmented Generation (RAG)

2026
