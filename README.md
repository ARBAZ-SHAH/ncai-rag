# NCAI RAG PDF Chatbot

A clean one-day MVP RAG application for an NCAI pilot internship assignment. The app accepts a PDF upload, extracts text, builds an in-memory semantic retrieval index, and answers questions using only the uploaded document.

## Features

- PDF upload through a Streamlit interface
- Page-wise text extraction with `pypdf`
- Overlapping character chunks with page metadata
- In-memory vector retrieval using `sentence-transformers`
- Cosine-similarity search with `scikit-learn`
- Groq-hosted Llama model for answer generation
- Strict RAG prompt that avoids answering outside the uploaded PDF
- Optional source chunk display
- No authentication, database, or permanent chat storage
- Render-ready deployment configuration

## Project Structure

```text
ncai-rag-pdf-chatbot/
|-- app.py
|-- requirements.txt
|-- .env.example
|-- .gitignore
|-- README.md
|-- render.yaml
`-- src/
    |-- __init__.py
    |-- config.py
    |-- pdf_loader.py
    |-- text_splitter.py
    |-- retriever.py
    |-- llm_client.py
    `-- rag_pipeline.py
```

## Local Setup

1. Create and activate a virtual environment.

```bash
python -m venv .venv
```

On Windows PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Create a local environment file.

```bash
cp .env.example .env
```

4. Edit `.env` and add your Groq API key.

```env
GROQ_API_KEY=your_actual_groq_api_key
GROQ_MODEL=llama-3.1-8b-instant
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
TOP_K=4
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
```

5. Run the app.

```bash
streamlit run app.py
```

## Environment Variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | Yes | None | API key used by the Groq Python SDK. |
| `GROQ_MODEL` | No | `llama-3.1-8b-instant` | Groq chat model used for generation. |
| `EMBEDDING_MODEL` | No | `sentence-transformers/all-MiniLM-L6-v2` | SentenceTransformer model used for embeddings. |
| `TOP_K` | No | `4` | Number of chunks retrieved for each question. |
| `CHUNK_SIZE` | No | `1000` | Approximate chunk size in characters. |
| `CHUNK_OVERLAP` | No | `200` | Character overlap between consecutive chunks. |

## Render Deployment

1. Push this project to a GitHub repository.
2. Create a new Render Web Service from that repository.
3. Render can use the included `render.yaml`.
4. Add `GROQ_API_KEY` in the Render dashboard under Environment.
5. Deploy the service.

The configured start command is:

```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

## Limitations

- The retrieval index is stored only in memory and is rebuilt when a new PDF is uploaded.
- Chat history is not stored permanently.
- Scanned PDFs without embedded text may return little or no content because OCR is not included.
- Very large PDFs may be slow or memory-heavy on free hosting.
- Answers depend on the quality of extracted text and retrieved chunks.

## Future Improvements

- Add OCR support for scanned PDFs.
- Add citations with direct page references in every answer.
- Add streaming responses from the LLM.
- Add document size limits and better progress reporting.
- Add persistent vector storage for multi-document workflows.
- Add automated tests for PDF loading, chunking, and retrieval.
