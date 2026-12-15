# NEXUS

NEXUS is an experimental local-first AI workspace with a small decoder-only Transformer baseline, a local API, a browser chat interface and a controlled incremental-training loop.

## Current limitations

The current network is a tiny character-level model trained from random initialization. It is a research baseline, not a capable general-purpose assistant. Training it longer will not turn it into a modern 1B-parameter language model. A pretrained base model is the next major quality milestone; this trainer is a safe foundation for experiments, not a substitute for large-scale pretraining.

## Learning workflow

1. Put UTF-8 `.txt` material you have permission to use in `data/corpus/`.
2. Open **Обучение** in the app and start a run.
3. If a checkpoint exists, NEXUS resumes its weights and tokenizer instead of initializing random weights.
4. The trainer evaluates on a held-out portion of the corpus and only promotes a checkpoint when validation loss improves over the previous checkpoint on that run's split.
5. Checkpoints are written atomically. If a run fails to improve, the previous checkpoint remains.

Use high-quality, factual, deduplicated sources. Do not add private data or copyrighted content without permission. Lower validation loss is only a proxy metric; it does not prove factual accuracy or broad capability.

## Hardware safeguards

The UI starts with a 10 GB process RAM budget and batch size 1. The trainer checks process memory periodically and stops when the threshold is reached. This is a safety stop, not a hard OS-level memory cap: Windows, CUDA drivers and other libraries may allocate memory outside the Python process. GPU memory is separate from system RAM.

The GTX 1650 4 GB may or may not be exposed by the installed PyTorch/CUDA build. If CUDA is unavailable, training runs on CPU and will be slow. The defaults prioritize conservative memory use over speed.

## Install

Use Python 3.11+. Install a PyTorch build compatible with your NVIDIA driver, then:

```bash
python -m pip install -r requirements.txt
```

Check GPU availability:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Run

Terminal 1:

```bash
uvicorn nexus.api:app --host 127.0.0.1 --port 8000
```

Terminal 2:

```bash
python -m http.server 5173 --directory app
```

Open http://127.0.0.1:5173.

## Direct training

```bash
python scripts/train.py --data data/corpus --out data/checkpoints/nexus.pt --steps 3000 --batch-size 1 --seq-len 256 --ram-limit-gb 10
```

Add `--resume` to continue an existing checkpoint. The UI does this automatically when one exists.

## Checks

```bash
python -m compileall -q nexus scripts tests
pytest -q
node --check app/app.js
```
