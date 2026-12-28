FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Ingest documents at build time so the image is self-contained
RUN python ingest.py

# Usage: docker run -e GEMINI_API_KEY=... rag-app "your question"
ENTRYPOINT ["python", "rag.py"]
