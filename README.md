# DocuReader
A Retrieval-Augmented Generation (RAG) application that enables
users to ask natural-language questions about uploaded PDF documents
and receive grounded answers with page-level citations.

## Features
- PDF text extraction and page metadata preservation
- Overlapping text chunking
- Semantic search using 384-dimensional embeddings
- FAISS vector indexing with cosine similarity
- Gemini-powered answer generation
- Page-level source citations
- Rejection of unsupported questions
- Interactive Streamlit interface
- Retrieval and generation performance evaluation

## System Architecture
```mermaid
flowchart TD
    A[PDF Upload] --> B[Text Extraction]
    B --> C[Text Chunking]
    C --> D[Sentence Transformer Embeddings]
    D --> E[FAISS Vector Index]
    F[User Question] --> G[Query Embedding]
    E --> H[Semantic Retrieval]
    G --> H
    H --> I[Context and Prompt Construction]
    I --> J[Gemini LLM]
    J --> K[Answer with Page Citations]
```

## Technology Stack
| Technology | Purpose |
|---|---|
| Python | Application development |
| Streamlit | User interface |
| PyPDF | PDF text extraction |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| FAISS | Vector indexing and similarity search |
| Gemini API | Answer generation |
| Pandas | Evaluation and analysis |

## Performance Evaluation
The system was evaluated using 20 questions across two documents,
including direct, paraphrased, synthesis and unanswerable questions.

- 180 retrieval experiments across nine configurations
- 60 generated responses across three configurations

### Selected Configuration
- Chunk size: 1,000 characters
- Chunk overlap: 200 characters
- Top-k: 3
- Minimum similarity threshold: 0.2

| Metric | Result |
|---|---:|
| Retrieval Hit Rate | 86.67% |
| Retrieval Recall | 80.00% |
| Mean Reciprocal Rank | 0.7778 |
| Weighted Answer Correctness (answerable questions) | 80.00% |
| Weighted Overall Evaluation Score | 85.00% |
| Unanswerable Question Rejection | 100% (5/5) |
| Average Response Time | 1.14 seconds |

## Installation
Clone or download the repository.

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a local `.env` file containing your Gemini API key,
using the environment variable name specified in `llm.py`.

Run the application:

```bash
streamlit run app.py
```

## Limitations
- Scanned PDFs may require OCR.
- Retrieval quality depends on document structure and embedding relevance.
- Answer generation depends on Gemini API availability.
- Evaluation used a small development dataset and AI-assisted scoring.
- Results have not been validated on an independent test dataset.

## Author
Aliya Shaikh

MS Data Analytics Engineering  
George Mason University
