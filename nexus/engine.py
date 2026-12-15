from pathlib import Path
import torch
from nexus.config import ModelConfig
from nexus.model import NexusLM
from nexus.tokenizer import ByteTokenizer

class NexusEngine:
    def __init__(self,path,device=None):
        self.path=Path(path); self.device=torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")); self.tokenizer=ByteTokenizer(); self.model=None; self.name="not-loaded"
        if self.path.is_file(): self.load()
    @property
    def ready(self): return self.model is not None
    def load(self):
        try: data=torch.load(self.path,map_location=self.device,weights_only=True)
        except TypeError: data=torch.load(self.path,map_location=self.device)
        c=ModelConfig.from_dict(data["config"]); model=NexusLM(c).to(self.device); model.load_state_dict(data["model_state"]); model.eval(); self.model=model; self.name=data.get("model_name","NEXUS experimental GPT")
    @torch.inference_mode()
    def reply(self,messages,max_new_tokens=160):
        if not self.ready: raise RuntimeError("No trained NEXUS checkpoint")
        prompt="NEXUS conversation:\n"+"".join(("User" if m["role"]=="user" else "Assistant")+": "+m["content"]+"\n" for m in messages[-8:])+"Assistant:"
        ids=self.tokenizer.encode(prompt)[-self.model.config.seq_len:]; x=torch.tensor([ids],dtype=torch.long,device=self.device); out=self.model.generate(x,max_new_tokens=max_new_tokens)[0,len(ids):].tolist()
        return self.tokenizer.decode(out).split("\nUser:",1)[0].strip()
