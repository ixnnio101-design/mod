# NEXUS

NEXUS is an experimental local-first language-model project. It contains a small decoder-only Transformer trained from randomly initialized weights, a local API and a browser chat interface.

## Current status and limitations

This is a research baseline, not a ChatGPT/Claude-class assistant. The repository does not contain a pretrained checkpoint or a large curated training corpus. A model trained from scratch on a home PC will be very limited; additional training time cannot compensate for insufficient model capacity and data.

The tokenizer is corpus-built and character-based. It handles Russian Unicode text without expanding every Cyrillic character into multiple UTF-8 byte tokens. Characters absent from the training corpus map to an unknown token.

## Hardware starting point

For a 4 GB GPU, begin with the conservative defaults: 2 Transformer layers, width 64, context 256 and batch size 2. If CUDA runs out of memory, reduce batch size to 1, then reduce context or width. The GTX 1650 is supported only if the installed PyTorch build and driver expose CUDA correctly. Otherwise training falls back to CPU and will be slower.

## Install

Use Python 3.11 or newer. Install a PyTorch build matching the installed NVIDIA driver from the official PyTorch selector, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

Check whether PyTorch sees the GPU:

```bash
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Prepare data and train

Place UTF-8 plain-text files in `data/corpus/`. Use text you have permission to use. Do not include private data or copyrighted books/articles without the necessary rights. The data must contain enough material for both training and validation; the script stops with an explicit error if it is too small.

```bash
python scripts/train.py --data data/corpus --out data/checkpoints/nexus.pt
```

Optional settings:

```bash
python scripts/train.py --steps 3000 --batch-size 2 --seq-len 256 --dim 64 --layers 2 --heads 4
```

The script builds a tokenizer from the corpus, trains from scratch, reports training and validation loss, and saves the best checkpoint. A falling validation loss is a useful signal but does not prove that the model gives accurate or helpful answers.

## Run

In one terminal:

```bash
uvicorn nexus.api:app --host 127.0.0.1 --port 8000
```

In another terminal:

```bash
python -m http.server 5173 --directory app
```

Open http://127.0.0.1:5173. The API reports that the model is unavailable until a checkpoint has been trained and saved.

## Checks

```bash
python -m compileall -q nexus scripts tests
pytest -q
node --check app/app.js
```
