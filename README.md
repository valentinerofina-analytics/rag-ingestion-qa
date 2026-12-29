# RAG Ingestion Pipeline + Q&A

A Retrieval-Augmented Generation (RAG) app: documents are ingested into a vector database, and questions are answered by an LLM using only the retrieved context.

## Pipeline
```
docs/ (txt, pdf) -> load -> split into chunks -> embed -> Chroma
question -> retrieve top chunks -> Gemini -> answer + sources
```

## Tech stack
Python, LangChain, ChromaDB, Sentence Transformers, Google Gemini API, PyTest, Docker

## Run locally
```bash
pip install -r requirements.txt
python ingest.py                      # build the vector store from docs/
$env:GEMINI_API_KEY = "your-key"      # PowerShell
python rag.py "how long does express delivery take"
python -m pytest -q
```

## Example
| Question | Answer |
|---|---|
| do you offer international shipping | No, international shipping is not available yet. |
| how long does express delivery take | Express delivery takes 1 to 2 business days. |
| what is your CEO name | I don't know. (not in the documents, no hallucination) |

## Design notes
- Chunk size 500 with overlap 50, so context is not lost at chunk boundaries.
- The prompt restricts the LLM to the retrieved context, which reduces hallucination.
- Tests mock the LLM call, so they run fast and need no API key.
- The model name is set via the `GEMINI_MODEL` environment variable.

## Project structure
- `ingest.py`: load, chunk, embed, store
- `rag.py`: retrieve + generate answer
- `tests/`: PyTest unit tests
- `docs/`: source documents
- `Dockerfile`: containerized service

## Run with Docker
```bash
docker build -t rag-app .
docker run --rm -e GEMINI_API_KEY=your-key rag-app "how long does express delivery take"
```
The image ingests the documents at build time, so the container is self-contained. The API key is passed at runtime and never stored in the image.

## Known limitations
- The image is large (about 10 GB) because the default PyTorch install includes GPU libraries. A CPU-only PyTorch build would shrink it a lot.

## PDF support
`docs/sample.pdf` (a fictional 6-page product guide) is included to demonstrate PDF ingestion. Example: asking "How do I factory reset the hub?" returns the 12-second reset-button steps with `docs/sample.pdf` as the source.
