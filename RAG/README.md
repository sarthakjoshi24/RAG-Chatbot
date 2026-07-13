# Local RAG with LangGraph & Ollama

A fully local Retrieval-Augmented Generation (RAG) chatbot built with **Streamlit**, **LangGraph**, **LangChain**, **Chroma**, and **Ollama**. It answers questions over a markdown knowledge base using hybrid retrieval (BM25 + vector MMR) and includes an optional LLM-as-Judge evaluation pipeline.

Everything runs locally against Ollama models — no external API keys are required.

## Architecture

The chat pipeline is a `LangGraph` state machine (`rag_graph.py`):

```
START -> contextualize_query -> retrieve -> generate -> [evaluate] -> END
```

- **contextualize_query** — rewrites follow-up questions into standalone queries using chat history.
- **retrieve** — hybrid search combining a `BM25Retriever` (keyword) and a Chroma vector retriever (MMR search), merged with an `EnsembleRetriever` (0.4 BM25 / 0.6 vector).
- **generate** — answers the question using only the retrieved context.
- **evaluate** — (optional) scores the answer with an LLM judge across 6 binary metrics: `answer_correctness`, `context_recall`, `answer_similarity`, `context_relevancy`, `faithfulness`, `answer_relevancy`.

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) installed and running locally
- The following Ollama models pulled:

```bash
ollama pull llama3.1
ollama pull mxbai-embed-large
```

- A custom judge model built from the included `Modelfile`:

```bash
ollama create llama-maverick -f Modelfile
```

## Setup

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate   # on Windows
pip install -r requirements.txt
```

2. Configure environment variables in `.env` (already created with sensible defaults):

| Variable | Default | Description |
|---|---|---|\
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `LLM_MODEL` | `llama3.1` | Model for query rewriting & generation |
| `EMBEDDING_MODEL` | `mxbai-embed-large` | Model for document/query embeddings |
| `JUDGE_MODEL` | `llama-maverick` | Model for LLM-as-Judge evaluation |
| `CORPORA_BASE_PATH` | `./data/corpora` | Root folder containing corpus subfolders |
| `DB_PATH` | `./chroma_db_mxbai` | Base path for the Chroma vector store |
| `DEFAULT_CORPUS` | `corpus_50` | Corpus folder used by default |
| `MAX_EVAL_QUESTIONS` | `30` | Max new questions per batch evaluation run |

3. Place your knowledge base documents (`.md`, `.txt`, `.rst`, `.adoc`) under `data/corpora/<corpus_name>/`. A sample corpus (`corpus_50`) is included.

## Running the app

```bash
streamlit run app.py
```

The first run will chunk the corpus and build a Chroma vector store at `chroma_db_mxbai_<corpus_name>/` (cached for subsequent runs). Use the chat box to ask questions about the loaded corpus.

### Evaluation mode

Check **"Enable Evaluation Mode"** in the sidebar to score each answer with the LLM judge, or click **"Run Full Corpus Evaluation"** to batch-evaluate every question in `questions.json` and view aggregate metrics/plots.

## Running evaluation from the CLI

```bash
python batch_evaluator.py
```

This evaluates all questions in `questions.json` against the corpus, writing per-question results to `results/<corpus_name>_evaluation.csv` and a summary to `results/summary_results.csv`. Re-running skips questions that were already evaluated.

## Project structure

```
app.py                  Streamlit UI and chat/evaluation entry point
rag_graph.py            LangGraph pipeline (contextualize -> retrieve -> generate -> evaluate)
chunking_embedding.py   Document loading, chunking, and Chroma vector store management
llm_judge.py            LLM-as-Judge metric prompts and scoring
batch_evaluator.py      Batch evaluation runner over questions.json
evaluation.py           Loads questions.json into evaluation question records
plot_results.py         Summary statistics / plotting of evaluation results
questions.json          Evaluation questions with ground-truth answers
Modelfile               Ollama Modelfile defining the llama-maverick judge model
data/corpora/           Knowledge base document corpora
results/                Generated evaluation CSVs and plots
```

## Troubleshooting

- **"Corpus not found"** — ensure `data/corpora/<DEFAULT_CORPUS>/` exists and contains supported files.
- **Connection errors to Ollama** — confirm `ollama serve` is running and `OLLAMA_BASE_URL` matches its address.
- **Judge scores are all `None`** — make sure the `llama-maverick` model was created via `ollama create llama-maverick -f Modelfile` and matches `JUDGE_MODEL`.
- **Stale vector store after editing the corpus** — delete the corresponding `chroma_db_mxbai_<corpus_name>/` folder to force a rebuild.
