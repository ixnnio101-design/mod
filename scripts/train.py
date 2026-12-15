import argparse
import sys
from pathlib import Path

# Allow `python scripts/train.py` from the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from nexus.config import ModelConfig
from nexus.model import NexusLM
from nexus.tokenizer import CharacterTokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="Train the NEXUS language model from scratch.")
    parser.add_argument("--data", type=Path, default=Path("data/corpus"))
    parser.add_argument("--out", type=Path, default=Path("data/checkpoints/nexus.pt"))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    if min(args.steps, args.batch_size, args.seq_len, args.dim, args.layers, args.heads, args.eval_every) < 1:
        raise SystemExit("All size and step arguments must be positive.")

    torch.manual_seed(args.seed)
    files = sorted(args.data.rglob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt training files found in {args.data}. Add a UTF-8 corpus first.")

    chunks = []
    for path in files:
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise SystemExit(f"{path} is not valid UTF-8: {exc}") from exc
        if content.strip():
            chunks.append(content.strip())
    raw_text = "\n\n".join(chunks)
    if len(raw_text) < 2 * (args.seq_len + 2):
        raise SystemExit("Corpus is too small for the selected context length. Add more text or reduce --seq-len.")

    tokenizer = CharacterTokenizer.train(raw_text)
    tokens = torch.tensor(tokenizer.encode(raw_text), dtype=torch.long)
    cut = int(len(tokens) * 0.9)
    minimum = args.seq_len + 2
    if cut < minimum or len(tokens) - cut < minimum:
        raise SystemExit("Training or validation split is too small. Add more text or reduce --seq-len.")

    train_tokens, val_tokens = tokens[:cut], tokens[cut:]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        dim=args.dim,
        n_layers=args.layers,
        n_heads=args.heads,
        seq_len=args.seq_len,
    )
    config.validate()
    model = NexusLM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_val = float("inf")

    print(f"Device: {device}")
    print(f"Corpus: {len(raw_text):,} characters; vocabulary: {tokenizer.vocab_size:,}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    def make_batch(source):
        max_start = len(source) - args.seq_len - 1
        starts = torch.randint(0, max_start + 1, (args.batch_size,))
        x = torch.stack([source[start:start + args.seq_len] for start in starts])
        y = torch.stack([source[start + 1:start + args.seq_len + 1] for start in starts])
        return x.to(device), y.to(device)

    @torch.no_grad()
    def evaluate():
        model.eval()
        losses = []
        for _ in range(5):
            x, y = make_batch(val_tokens)
            _, loss = model(x, y)
            losses.append(loss.item())
        model.train()
        return sum(losses) / len(losses)

    for step in range(1, args.steps + 1):
        model.train()
        x, y = make_batch(train_tokens)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            val_loss = evaluate()
            print(f"step {step}/{args.steps} train={loss.item():.4f} validation={val_loss:.4f}")
            if val_loss < best_val:
                best_val = val_loss
                args.out.parent.mkdir(parents=True, exist_ok=True)
                temporary = args.out.with_suffix(args.out.suffix + ".tmp")
                torch.save(
                    {
                        "config": config.to_dict(),
                        "tokenizer": tokenizer.to_dict(),
                        "model_state": model.state_dict(),
                        "model_name": "NEXUS character-GPT experimental baseline",
                        "step": step,
                        "val_loss": val_loss,
                    },
                    temporary,
                )
                temporary.replace(args.out)

    print(f"Best validation loss: {best_val:.4f}; checkpoint: {args.out}")


if __name__ == "__main__":
    main()
