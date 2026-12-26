# Local LLM API (CPU-Friendly)

A beginner-friendly FastAPI demo that runs **DistilGPT-2** (~82M parameters, ~330 MB) locally on **CPU** — no GPU or cloud API key required. Interact with the model through FastAPI's built-in **Swagger UI** (`/docs`) instead of a Jupyter notebook.

Works identically on **Windows** and **macOS/Linux**.

---

## 1. One-Time Setup (`uv`)

This project uses [`uv`](https://docs.astral.sh/uv/) to manage Python 3.12 and dependencies.

### macOS / Linux
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Windows (PowerShell)
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Install Project Dependencies

Clone or enter the repository, then sync the environment:

```bash
uv sync
```

#### CPU-Only PyTorch Note (Linux)
On **macOS** and **Windows**, the default PyPI `torch` wheel is already CPU-only. On **Linux**, if you want to avoid downloading the larger CUDA-enabled PyTorch wheel, install the CPU-only wheel explicitly:

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## 2. Run the Server

Start the API using the project script:

```bash
uv run local-llm-api
```

Or run `uvicorn` directly:

```bash
uv run uvicorn local_llm_api.main:app --host 127.0.0.1 --port 8000
```

> **Why no `--reload`?**
> The model is loaded into RAM once at startup via FastAPI's `lifespan` hook. Omitting `--reload` avoids reloading the model weights into memory on every file save.

Open **Swagger UI** in your browser:
- **Interactive Docs:** http://127.0.0.1:8000/docs

---

## 3. Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Returns server status, whether the model is loaded, and the active device (`cpu`). |
| `GET` | `/model-info` | Live model architecture (`parameters`, `layers`, `attention_heads`, `hidden_size`, `max_context_tokens`) and Python/PyTorch/Transformers environment versions. |
| `POST` | `/generate` | Generates 1–3 text continuations with token counts, latency, tokens/sec, and full sampling controls (`do_sample`, `temperature`, `top_p`, `top_k`, `seed`, `return_full_text`, `stop_at_newline`). |
| `POST` | `/next-tokens` | Shows the top-K candidate next tokens and their probabilities for a given prompt. |

---

## 4. Sample Prompts for `distilgpt2`

> **Important:** `distilgpt2` is a **base text-completion (autocomplete) model**, not an instruction-tuned chat model like ChatGPT. Give it the beginning of a sentence or paragraph to continue, rather than asking it a direct question.

Swagger UI includes a dropdown of ready-made examples on `POST /generate`. You can also try:

- `"Software engineers who learn AI will"`
- `"The most important lesson I learned while building APIs is"`
- `"In the future, running small language models on laptops will"`
- `"Once upon a time in a quiet server room,"`

Things to experiment with:
- Set `num_return_sequences` to `3` and pass a `seed` (e.g., `42`) to see reproducible probabilistic outputs.
- Toggle `do_sample` to `false` (with `num_return_sequences: 1`) to see deterministic **greedy decoding**.
- Toggle `return_full_text` to `false` to see only the newly generated continuation.
- Try `POST /next-tokens` with `"Software engineers who learn AI will"` to see the exact probabilities the model assigns to the next word.

---

## 5. Running Tests

```bash
uv run pytest
```

---

## 6. Where the Model Is Stored

- **This repository:** Downloaded model files are stored locally inside `./models/` (kept in Git via `models/.gitkeep`, while the downloaded weights themselves are gitignored).
- **Default Hugging Face cache (if `cache_dir` is not set):**
  - **macOS / Linux:** `~/.cache/huggingface/hub`
  - **Windows:** `%USERPROFILE%\.cache\huggingface\hub`

The ~330 MB download happens only on the first run; subsequent startups load the weights directly from disk.
