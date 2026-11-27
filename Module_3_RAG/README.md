# AI University Academic Advisor

## 1. Project Overview

AI University Academic Advisor is an intelligent question-answering application based on Retrieval-Augmented Generation (RAG). The system is designed to help university students and academic staff access information about academic policies, procedures, and regulations through natural language queries.

Traditional large language models may provide inaccurate or outdated information about institution-specific academic rules. This project addresses this limitation by combining a large language model with a dedicated academic knowledge base.

## 2. Project Objectives

The main objectives of the project are:

- Provide accurate and context-aware answers to academic questions.
- Retrieve relevant information from a dedicated knowledge base.
- Reduce hallucinations through document-grounded generation.
- Provide transparent references to information sources.
- Demonstrate the practical implementation of a complete RAG pipeline.
- Evaluate the effectiveness of RAG compared to standard LLM responses.

## 3. Target Audience

The application is intended for:

- University students.
- Academic advisors.
- Faculty members.
- Academic administration staff.
- Prospective students.

## 4. Dataset Concept

The knowledge base will consist of structured academic policy documents covering the following topics:

| Document | Description |
|---|---|
| Credit System | ECTS, academic workload, and credit requirements |
| Attendance Policy | Attendance requirements and absence procedures |
| Assessment Policy | Grading, examinations, and reassessment |
| Registration Policy | Course registration, prerequisites, and withdrawal |
| Academic Integrity | Plagiarism, academic misconduct, and responsible AI use |
| Graduation Requirements | Credit completion and graduation conditions |

The initial dataset will contain representative academic policy documents prepared specifically for this educational prototype.

The documents will be stored in Markdown format and annotated with metadata, including:

- Document ID
- Document title
- Category
- Section
- Source
- Version
- Document status

The dataset will be divided into meaningful text chunks to support semantic retrieval.

Synthetic academic policies will be clearly identified as demonstration data and must not be interpreted as official university regulations.

## 5. System Architecture

The system consists of two main pipelines.

### 5.1. Data Ingestion Pipeline

1. Load academic policy documents.
2. Extract and preprocess document content.
3. Split documents into meaningful text chunks.
4. Generate vector embeddings for each chunk.
5. Store embeddings, text, and metadata in a local vector database.

### 5.2. Question-Answering Pipeline

1. Receive a natural language question from the user.
2. Convert the question into a vector embedding.
3. Perform semantic similarity search in the vector database.
4. Retrieve the most relevant document chunks.
5. Combine the retrieved context with the original question.
6. Send the augmented prompt to the LLM.
7. Generate and display an answer with source references.

```mermaid
flowchart TD
    A[Academic Policy Documents] --> B[Text Preprocessing and Chunking]
    B --> C[Embedding Model]
    C --> D[(ChromaDB Vector Database)]

    E[User Question] --> F[Streamlit Interface]
    F --> G[Query Embedding]
    G --> H[Vector Similarity Search]
    D --> H
    H --> I[Retrieved Context]
    I --> J[Augmented Prompt]
    F --> J
    J --> K[Large Language Model]
    K --> L[Answer with Source References]
    L --> F
```

## 6. Technical Specifications

| Component | Selected Technology |
|---|---|
| Operating System | Windows |
| Programming Language | Python |
| Vector Database | ChromaDB |
| Embedding Library | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Embedding Dimension | 384 |
| Similarity Metric | Cosine Similarity |
| LLM Provider | Configurable LLM provider |
| User Interface | Streamlit |
| Dataset Format | Markdown and JSON |
| Configuration | Environment Variables |
| Version Control | Git and GitHub |

The embedding model will run locally, eliminating the need for an external embedding API.

ChromaDB will provide persistent local storage and vector search capabilities.

The LLM client will be implemented as a separate component to support flexible integration with EPAM DIAL, OpenAI, or another compatible provider.

## 7. Functional Requirements

- FR-01: The system shall load academic policy documents.
- FR-02: The system shall split documents into searchable text chunks.
- FR-03: The system shall generate vector embeddings.
- FR-04: The system shall store embeddings and metadata in a persistent vector database.
- FR-05: The system shall accept natural language questions.
- FR-06: The system shall retrieve relevant documents using vector similarity search.
- FR-07: The system shall combine retrieved documents with the user question.
- FR-08: The system shall generate answers using an LLM.
- FR-09: The system shall display answers and supporting source references.
- FR-10: The system shall indicate when sufficient information is unavailable.
- FR-11: The system shall display retrieved document relevance scores.
- FR-12: The system shall support comparison between RAG and non-RAG responses.

## 8. Non-Functional Requirements

- Usability: The application should provide a simple and intuitive interface.
- Modularity: Embedding, database, retrieval, and generation components should be implemented separately.
- Reproducibility: Installation and execution instructions should be documented.
- Security: API keys must not be stored in the Git repository.
- Privacy: The dataset must not contain personal or confidential student information.
- Transparency: Generated answers should include references to retrieved documents.
- Maintainability: New academic documents should be added without redesigning the application.
- Cost Efficiency: Local and open-source components should be used whenever possible.

## 9. Hallucination Mitigation

The RAG pipeline will instruct the language model to answer academic policy questions using the retrieved context.

If the retrieved documents do not provide sufficient information, the system should explicitly indicate that the answer cannot be determined from the available knowledge base.

Retrieved source documents will be displayed to allow users to verify generated responses.

## 10. Evaluation Strategy

The system will be evaluated using a collection of predefined academic questions with expected answers and relevant source documents.

The evaluation dataset will include:

- Direct factual questions.
- Questions requiring information from multiple documents.
- Paraphrased questions.
- Questions requiring simple calculations.
- Questions outside the knowledge base.

The following evaluation criteria will be considered:

- Retrieval accuracy using Hit Rate@K.
- Answer correctness.
- Source attribution accuracy.
- Faithfulness to retrieved context.
- Ability to reject unsupported questions.
- Response latency.

A comparison between RAG-enabled and standard LLM responses will demonstrate the contribution of the retrieval component.

## 11. Limitations

- The initial knowledge base is limited in size and scope.
- Synthetic policies may differ from actual university regulations.
- Answer quality depends on the quality of the source documents and retrieved context.
- The selected embedding model is primarily intended for English-language text.
- The LLM may still generate inaccurate or unsupported statements.
- External LLM providers may require internet access and API credentials.
- The application is an educational prototype and does not replace official academic advising.
- The system does not access student records or university information systems.

## 12. Expected Results

The expected outcome is a functional RAG-based academic advisor capable of retrieving relevant academic information and generating context-aware responses with transparent source references.

The project will demonstrate the complete RAG workflow, including document preparation, embedding generation, vector storage, semantic retrieval, prompt augmentation, LLM integration, and user interface implementation.

## 13. Demonstration Video

The demonstration video will present:

- Project documentation.
- Dataset structure.
- Local vector database.
- Embedding generation.
- Data ingestion.
- LLM integration.
- Streamlit interface.
- Complete RAG workflow.
- Example questions and answers.

**Video link:** To be added after implementation and testing.

## 14. Project Information

**Project:** AI University Academic Advisor

**Author:** Kamila Orynbekova

**Course:** Generative AI — EPAM / Tech Orda

**Module:** Module 3 — Retrieval-Augmented Generation (RAG)

**Status:** In development
