# Research Paper RAG

Upload research PDFs, ask questions about one paper, or compare 2-4 papers.

## How it works
PDF → text chunks → Ollama embeddings (nomic-embed-text) → Pinecone search → Gemini answer

## Setup
1. Install the Python packages in a virtual environment (`.venv`).
2. Install Ollama and run `ollama pull nomic-embed-text`.
3. Create a `.env` file with `PINECONE_API_KEY`, `GEMINI_API_KEY` and, optionally, `PINECONE_INDEX` and `GEMINI_MODEL`.
4. Create the Pinecone index in the dashboard (768 dimensions for this embedding model).

## Run
With Ollama running:

    ./.venv/bin/python3 -m uvicorn app:app --reload

Open http://127.0.0.1:8000

## Limitations
- Answers use only the retrieved passages, so details can be missed.
- Graphs and scanned pages are not read; equations may be garbled.
- Paper text is sent to Pinecone and Gemini.
- Check all numbers and citations against the PDF.p


<img width="1416" height="788" alt="Screenshot 2026-12-30 at 12 41 48 PM" src="https://github.com/user-attachments/assets/c7763a79-6431-4dac-922a-249dedcb85f0" />



