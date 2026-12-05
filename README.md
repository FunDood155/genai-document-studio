# GenAI Document Studio

A local **Chat With Your Documents** app built for Codomax Digital Solutions' Generative AI Internship, Module 04. Upload a document, inspect ranked passages, then compare a Gemini answer using those passages with an answer to the same question in Normal LLM mode.

## How it works

```mermaid
flowchart LR
    Upload["PDF, TXT or Markdown"] --> Chunk["Extract and chunk"]
    Chunk --> Model["Local MiniLM ONNX"]
    Model --> Chroma["Persistent Chroma"]
    Question["Question"] --> Model
    Chroma --> Passages["Ranked passages"]
    Passages --> Gemini["Gemini RAG answer"]
    Question --> Normal["Gemini Normal answer"]
```

The Flask/Jinja app serves a vanilla JavaScript UI. pypdf extracts text page by page. A tokenizer-backed chunker prefers paragraph and sentence boundaries, then overlaps adjacent chunks. Chroma's explicit `ONNXMiniLM_L6_V2` function maps passages and questions into the same 384-dimensional space. Chroma searches a cosine index, with document filters applied within the query. The score shown is `1 − cosine distance`, a similarity measure.

RAG sends the question and a bounded set of original passages. Trusted instructions tell Gemini to treat passages as untrusted reference data, explain missing or conflicting evidence, and cite supplied IDs. Pydantic validates the native JSON output. The server maps valid IDs back to filenames, PDF pages or text line ranges. Normal LLM receives only the question and general instructions. The two answer cards remain separate so you can compare them.

## Setup on Windows using Git Bash

Install 64-bit Python 3.12 from [python.org](https://www.python.org/downloads/). The application and commands were exercised on Python **3.12.16** on Linux. Binary dependency resolution also passed for Windows x64 and Python 3.12. The Windows-specific activation path applies to Git Bash on your machine.

```bash
git clone --branch feature/module-04-document-studio https://github.com/FunDood155/genai-document-studio.git
cd genai-document-studio
py -3.12 -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements-dev.txt
test -f .env || cp .env.example .env
python -m pip check
python -m pytest -q
python -m services.embeddings
python -m flask --app app run
```

On Linux, create the environment with `python3.12 -m venv .venv` and activate it with `source .venv/bin/activate`. Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

The model demo or the first valid upload downloads Chroma's approximately 83 MB ONNX archive and reuses it on later runs. If the download fails, check connectivity and permissions for `data/model_cache/` and retry. The demo prints an actual vector preview and similarities. Local indexing and search work with `AI_ENABLED=false`.

For generation, confirm your dedicated Google AI Studio project has free-tier access to `gemini-3.5-flash-lite`. Enter your key directly in the local `.env`, set `AI_ENABLED=true`, and restart Flask. Gemini uses minimal thinking, a 1,024-token output cap, a 20-second provider timeout and one attempt. Available provider token counts and latency are displayed with answers.

## Try it

1. Index `samples/moonfern-demo.pdf` and `samples/moonfern-operations.md`. The PDF has two selectable-text pages and one intentionally blank page.
2. Ask “Where do we keep the projector for orientation?” and select **Search locally**. Expand the top passage and check PDF page 1. Set **Top-K** to 1 or select just the PDF to narrow the search.
3. With generation enabled, select **RAG** and click **Ask Gemini**. Inspect the citation for Cabinet Quartz-8. Leave the question in place, select **Normal LLM**, and ask again to compare the two cards.
4. Refresh to check the library, restart Flask to check persistence, and delete one document to check library isolation. Question and answer cards live in memory for the current page.

## Retrieval evaluation

```bash
python -m evaluation.run
# Optional, after confirming free-tier eligibility and enabling Gemini locally
python -m evaluation.run --live
```

The offline harness uses the real MiniLM model and Chroma in a temporary directory. Twelve labeled synthetic questions cover PDF pages, exact facts, paraphrases, distractors, a document filter, missing answers and an instruction embedded in a reference document. It prints the document, chunk, score and retrieval latency for each ranked result. A hit requires the expected document and the specific supporting text, plus the expected physical PDF page when applicable.

| Setting | Development hits | Held-out hits | Development unanswerable with no match | Held-out unanswerable with no match |
| --- | ---: | ---: | ---: | ---: |
| K=1, cutoff disabled | 2/3 | 4/5 | 0/2 | 0/2 |
| K=4, cutoff 0.25 | 3/3 | 4/5 | 2/2 | 1/2 |

The development queries placed unrelated passages below 0.06 and expected evidence above 0.30. The 0.25 cutoff filtered the unrelated items, while K=4 recovered the briefing evidence at rank two. Held-out MRR went from 0.800 to 0.700. A scoped receipt question scored 0.248 and was filtered out. A taxi question still matched the expense policy at 0.577 even though the passage gives no taxi allowance. This small, synthetic evaluation demonstrates a settings trade-off. Set `RELEVANCE_CUTOFF` in `.env` to experiment locally. The held-out queries share the same documents as development.

The optional live comparison makes up to eight calls across four matched questions. Evaluate each answer for correctness against the expected fact, support in the cited passage, source validity and appropriate refusal when evidence is missing. Each item can be marked pass or fail using the displayed answer and supplied sources. The harness reports available latency and token usage. A real Gemini comparison was not run during implementation because a project credential was unavailable. The offline injection fixture tests whether relevant evidence can be retrieved beside a distractor. It does not measure live instruction-following.

## Limits and local data

| Setting | Limits |
| --- | --- |
| Uploads | UTF-8 TXT/MD, text-based PDF. 5 MiB per file, 100 PDF pages, and 250,000 extracted characters. No OCR or password-protected PDFs. |
| Chunks | Target 190 embedding tokens, overlap about 35. Max 256 including special tokens and 4,000 characters per passage. Up to 500 chunks per upload. |
| Library | Up to 20 documents and 5,000 chunks. Duplicate bytes are detected by SHA-256. |
| Retrieval | Top-K 1–8, default 4. Question up to 2,000 characters and within the 256-token embedding limit. Up to 12,000 serialized passage characters sent to Gemini in RAG mode. |
| Storage | Original uploads are read in memory. Extracted passages and vectors live in `data/vector_db/`, the document manifest in `data/manifest.sqlite3`, and model files under `data/model_cache/`. |

Use one local Flask process per data directory. The library recovers interrupted indexing and deletion on startup. An incompatible configuration requires a new data directory and re-uploading the original documents. Deleting a document removes its entries from the active index and manifest. Chroma files or backups may retain historical bytes.

Documents and embeddings are processed locally. Only asking Gemini sends data to Google. RAG sends the question plus the supplied passages, and Normal LLM sends the question. Avoid sending confidential content. Local deletion does not remove provider-side records. Valid citation IDs establish which passages were used, but do not establish that every claim follows from them. Retain the default loopback bind for this single-user demo.

- [Chroma persistent client](https://docs.trychroma.com/docs/run-chroma/persistent-client)
- [Chroma default embedding function](https://docs.trychroma.com/docs/embeddings/embedding-functions)
- [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Gemini model and structured output](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite) · [Google API terms](https://ai.google.dev/gemini-api/terms)
