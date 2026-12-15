# NEXUS

Local-first AI research project. This branch is dedicated to NEXUS; the previous Minecraft-mod files are removed from this branch. The original `main` branch remains untouched as a recovery copy.

## Included
- Chat interface and local conversation history.
- FastAPI backend that reports clearly when no model checkpoint exists.
- From-scratch decoder-only Transformer in PyTorch.
- Fixed UTF-8 byte tokenizer (256 tokens), training script, checkpointing and tests.
- CPU support for small experiments.

## Reality check
This is a genuine research baseline, not a ChatGPT/Claude-class model. A small model trained on a home PC will not match frontier systems. The goal is to build a verifiable pipeline and improve it through data, training and evaluations. More waiting alone cannot make a smaller model equally capable.

## Setup
Install Python 3.11+, then install a PyTorch build suitable for your hardware from https://pytorch.org/get-started/locally/ and run:

```bash
pip install -r requirements.txt
```

Put legally usable UTF-8 text files in `data/corpus/`. Do not commit private, personal or copyrighted data. Train a small baseline:

```bash
python scripts/train.py --data data/corpus --out data/checkpoints/nexus.pt --steps 2000 --batch-size 4 --seq-len 128 --dim 128 --layers 4 --heads 4
```

These are starter settings, not a capable assistant recipe. Reduce dimensions and batch size if memory is insufficient. Run the API with `uvicorn nexus.api:app --host 127.0.0.1 --port 8000`. In another terminal run `python -m http.server 5173 --directory app` and open http://127.0.0.1:5173. The chat endpoint returns 503 until a trained checkpoint exists.

## Next
Build curated instruction data, implement streaming/cancellation and durable memory, add held-out reasoning/code/factuality evaluations, then optimize only when tests show a measurable gain. Device power affects latency and model size that fits in memory; different checkpoints can have different quality.
