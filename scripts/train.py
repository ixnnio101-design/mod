import argparse
from pathlib import Path
import torch
from nexus.config import ModelConfig
from nexus.model import NexusLM
from nexus.tokenizer import ByteTokenizer

def main():
 p=argparse.ArgumentParser(); p.add_argument("--data",type=Path,default=Path("data/corpus")); p.add_argument("--out",type=Path,default=Path("data/checkpoints/nexus.pt")); p.add_argument("--steps",type=int,default=2000); p.add_argument("--batch-size",type=int,default=4); p.add_argument("--seq-len",type=int,default=128); p.add_argument("--dim",type=int,default=128); p.add_argument("--layers",type=int,default=4); p.add_argument("--heads",type=int,default=4); p.add_argument("--lr",type=float,default=3e-4); p.add_argument("--eval-every",type=int,default=100); a=p.parse_args()
 if min(a.steps,a.batch_size,a.seq_len,a.eval_every)<1: p.error("steps, batch-size, seq-len and eval-every must be positive")
 files=list(a.data.rglob("*.txt"))
 if not files: raise SystemExit(f"Add UTF-8 .txt files to {a.data}")
 raw="\n\n".join(f.read_text(encoding="utf-8",errors="replace") for f in files); tokens=torch.tensor(ByteTokenizer().encode(raw),dtype=torch.long)
 if len(tokens)<2*(a.seq_len+2): raise SystemExit("Corpus too small for train/validation split; add text or reduce seq-len")
 cut=min(max(int(len(tokens)*.9),a.seq_len+2),len(tokens)-(a.seq_len+2)); train,val=tokens[:cut],tokens[cut:]
 device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); c=ModelConfig(dim=a.dim,n_layers=a.layers,n_heads=a.heads,seq_len=a.seq_len); c.validate(); model=NexusLM(c).to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr); best=float("inf")
 def batch(src):
  ix=torch.randint(0,len(src)-a.seq_len-1,(a.batch_size,)); return torch.stack([src[i:i+a.seq_len] for i in ix]).to(device),torch.stack([src[i+1:i+a.seq_len+1] for i in ix]).to(device)
 @torch.no_grad()
 def evaluate():
  model.eval(); vals=[]
  for _ in range(5):
   x,y=batch(val); _,loss=model(x,y); vals.append(loss.item())
  model.train(); return sum(vals)/len(vals)
 for step in range(1,a.steps+1):
  x,y=batch(train); opt.zero_grad(set_to_none=True); _,loss=model(x,y); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
  if step==1 or step%a.eval_every==0 or step==a.steps:
   v=evaluate(); print(f"step {step}/{a.steps} train={loss.item():.4f} validation={v:.4f}")
   if v<best:
    best=v; a.out.parent.mkdir(parents=True,exist_ok=True); tmp=a.out.with_suffix(".tmp"); torch.save({"config":c.to_dict(),"model_state":model.state_dict(),"model_name":"NEXUS byte-GPT experimental baseline","step":step,"val_loss":v},tmp); tmp.replace(a.out)
 print(f"Best validation loss: {best:.4f}; checkpoint: {a.out}")
if __name__=="__main__": main()
