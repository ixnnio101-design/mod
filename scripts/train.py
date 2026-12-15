from __future__ import annotations
import argparse, sys
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path: sys.path.insert(0,str(PROJECT_ROOT))
import torch
from nexus.config import ModelConfig
from nexus.model import NexusLM
from nexus.tokenizer import CharacterTokenizer

def parse_args():
 p=argparse.ArgumentParser(description="Train or continue NEXUS.")
 p.add_argument("--data",type=Path,default=Path("data/corpus")); p.add_argument("--out",type=Path,default=Path("data/checkpoints/nexus.pt"))
 p.add_argument("--steps",type=int,default=3000); p.add_argument("--batch-size",type=int,default=1); p.add_argument("--seq-len",type=int,default=256)
 p.add_argument("--dim",type=int,default=64); p.add_argument("--layers",type=int,default=2); p.add_argument("--heads",type=int,default=4)
 p.add_argument("--lr",type=float,default=1e-4); p.add_argument("--eval-every",type=int,default=100); p.add_argument("--seed",type=int,default=42)
 p.add_argument("--resume",action="store_true"); p.add_argument("--ram-limit-gb",type=float,default=10.0)
 return p.parse_args()

def atomic_save(payload,path):
 path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+".tmp"); torch.save(payload,tmp); tmp.replace(path)

def main():
 a=parse_args()
 if min(a.steps,a.batch_size,a.seq_len,a.dim,a.layers,a.heads,a.eval_every)<1 or a.ram_limit_gb<=0: raise SystemExit("Training parameters must be positive.")
 try:
  import psutil
  monitor=psutil.Process()
 except ImportError: monitor=None
 torch.manual_seed(a.seed)
 files=sorted(a.data.rglob("*.txt"))
 if not files: raise SystemExit(f"No .txt files in {a.data}. Add UTF-8 training material.")
 parts=[]
 for p in files:
  try: s=p.read_text(encoding="utf-8")
  except UnicodeDecodeError as e: raise SystemExit(f"{p} is not valid UTF-8: {e}")
  if s.strip(): parts.append(s.strip())
 raw="\n\n".join(parts)
 if len(raw)<2*(a.seq_len+2): raise SystemExit("Corpus too small for selected context length.")
 device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
 old=None
 if a.resume and a.out.is_file():
  try: old=torch.load(a.out,map_location="cpu",weights_only=True)
  except TypeError: old=torch.load(a.out,map_location="cpu")
  cfg=ModelConfig.from_dict(old["config"]); tok=CharacterTokenizer.from_dict(old["tokenizer"])
  if a.seq_len!=cfg.seq_len: raise SystemExit(f"Checkpoint context is {cfg.seq_len}; use --seq-len {cfg.seq_len}.")
  requested=(a.dim,a.layers,a.heads); actual=(cfg.dim,cfg.n_layers,cfg.n_heads)
  if requested!=(64,2,4) and requested!=actual: raise SystemExit(f"Cannot change architecture during resume; checkpoint uses {actual}.")
  print(f"Resuming checkpoint at step {old.get('step',0)}; unseen characters map to <unk>.")
 else:
  tok=CharacterTokenizer.train(raw); cfg=ModelConfig(vocab_size=tok.vocab_size,dim=a.dim,n_layers=a.layers,n_heads=a.heads,seq_len=a.seq_len); cfg.validate()
 tokens=torch.tensor(tok.encode(raw),dtype=torch.long); cut=int(len(tokens)*.9); minimum=cfg.seq_len+2
 if cut<minimum or len(tokens)-cut<minimum: raise SystemExit("Train/validation split too small; add material or reduce context.")
 train,val=tokens[:cut],tokens[cut:]
 model=NexusLM(cfg).to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
 if old:
  model.load_state_dict(old["model_state"])
  if "optimizer_state" in old:
   try: opt.load_state_dict(old["optimizer_state"])
   except (ValueError,KeyError): print("Optimizer state incompatible; using a fresh optimizer.")
 start=int(old.get("step",0)) if old else 0
 def batch(src):
  max_start=len(src)-cfg.seq_len-1; starts=torch.randint(0,max_start+1,(a.batch_size,))
  x=torch.stack([src[i:i+cfg.seq_len] for i in starts]); y=torch.stack([src[i+1:i+cfg.seq_len+1] for i in starts])
  return x.to(device),y.to(device)
 val_batches=[batch(val) for _ in range(8)]
 @torch.no_grad()
 def evaluate():
  model.eval(); values=[]
  for x,y in val_batches:
   _,loss=model(x,y); values.append(loss.item())
  model.train(); return sum(values)/len(values)
 baseline=evaluate() if old else float("inf"); best=baseline
 print(f"Device: {device}; RAM budget: {a.ram_limit_gb:.1f} GB")
 print(f"Corpus chars: {len(raw):,}; vocab: {tok.vocab_size:,}; parameters: {sum(p.numel() for p in model.parameters()):,}")
 if old: print(f"Current checkpoint validation loss: {baseline:.4f}")
 for local in range(1,a.steps+1):
  if monitor and local%10==0:
   used=monitor.memory_info().rss/(1024**3)
   if used>=a.ram_limit_gb:
    print(f"RAM safety stop at {used:.2f} GB (budget {a.ram_limit_gb:.2f} GB).",flush=True); break
  model.train(); x,y=batch(train); opt.zero_grad(set_to_none=True); _,loss=model(x,y); loss.backward()
  torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); step=start+local
  if local==1 or local%a.eval_every==0 or local==a.steps:
   vl=evaluate(); print(f"step {local}/{a.steps} (total {step}) train={loss.item():.4f} validation={vl:.4f}",flush=True)
   if vl<best:
    best=vl; atomic_save({"config":cfg.to_dict(),"tokenizer":tok.to_dict(),"model_state":model.state_dict(),
     "optimizer_state":opt.state_dict(),"model_name":"NEXUS experimental character language model",
     "step":step,"val_loss":vl,"corpus_chars":len(raw)},a.out)
    print(f"Improved checkpoint saved ({best:.4f}).",flush=True)
 if old and best>=baseline: print(f"Quality gate: no improvement over {baseline:.4f}; previous checkpoint retained.",flush=True)
 elif old: print(f"Quality gate: accepted validation improvement {baseline:.4f} -> {best:.4f}.",flush=True)
 else: print(f"Training finished; best validation loss {best:.4f}.",flush=True)

if __name__=="__main__": main()
