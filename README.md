# NEXUS

NEXUS is a local-first AI workspace. It combines a pretrained local language model, a persistent searchable knowledge base, internet research, and an experimental training sandbox.

## Main assistant model

The default assistant is **Qwen3 0.6B Q4_0 GGUF** from the `ggml-org/Qwen3-0.6B-GGUF` repository. The model file is about 429 MB and is downloaded to `models/` on the first install request. The model is Apache-2.0 licensed; review the model card and license before redistribution.

The GGUF runtime is `llama-cpp-python`. Chat inference runs locally. The default context is 3072 tokens, batch size 128, and up to four CPU threads. GPU layers are enabled only when the installed llama.cpp build reports GPU offload support. Set `NEXUS_GPU_LAYERS=12` to change the offload amount. GPU offload is not guaranteed by a generic CPU-only package build.

### Windows setup

Use Python 3.11 or 3.12. Install the Microsoft C++ build tools and CMake if pip must compile llama-cpp-python from source. For NVIDIA acceleration, llama.cpp must be built with a CUDA backend compatible with the installed NVIDIA driver and CUDA toolkit. Otherwise it runs on CPU. The model can still run on CPU with 16 GB RAM, although generation may be slower.

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If the llama-cpp-python installation fails, install its Windows-compatible wheel/build separately, then install the remaining requirements. Do not remove the package silently: without it NEXUS cannot run the GGUF model.

## Internet research and persistent memory

The **Обучение и знания** tab provides:
- one-click download and loading of the Qwen3 GGUF model;
- web search through DDGS;
- retrieval of a small number of public HTML/text pages;
- text extraction, chunking, deduplication and persistent storage in SQLite FTS5;
- source links and retrieved passages injected into the local model prompt;
- source/chunk counters.

The research fetcher rejects non-HTTP(S), localhost, private and non-public IP destinations, limits page size and follows only a small number of validated redirects. It does not execute page scripts or download arbitrary files.

**RAG is not weight training.** Research adds retrievable knowledge; it does not modify Qwen's neural weights. This is deliberate: blindly fine-tuning on scraped text can damage the model, amplify errors and create copyright/privacy problems. Real weight adaptation needs a separate curated dataset, supervised evaluation, a compatible training method and checkpoint rollback. The legacy character-model trainer remains available only as an experiment and does not train Qwen.

## Run

Terminal 1:

```bash
uvicorn nexus.api:app --host 127.0.0.1 --port 8000
```

Terminal 2:

```bash
python -m http.server 5173 --directory app
```

Open http://127.0.0.1:5173. The app uses the local API at http://127.0.0.1:8000 by default.

## Data locations

- `models/`: downloaded GGUF model (not committed to Git).
- `data/knowledge.sqlite3`: persistent research knowledge base.
- `data/corpus/`: optional text corpus for the legacy baseline trainer.
- `data/checkpoints/`: legacy experimental checkpoints.

## Checks

```bash
python -m compileall -q nexus scripts tests
pytest -q
node --check app/app.js
```

## Limitations

Qwen3 0.6B is a compact model, not a frontier model. RAG improves access to material saved by research but cannot guarantee factual correctness. Web search may be rate-limited or unavailable; source quality must be checked. Fine-tuning, automated practical exercises with independent grading, and autonomous multi-step skill training are not implemented yet.
