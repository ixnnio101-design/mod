import torch
from nexus.config import ModelConfig
from nexus.model import NexusLM
from nexus.tokenizer import ByteTokenizer

def test_tokenizer_round_trip():
 t=ByteTokenizer(); s="NEXUS — проверка UTF-8"; assert t.decode(t.encode(s))==s

def test_model_forward():
 m=NexusLM(ModelConfig(dim=32,n_layers=2,n_heads=4,seq_len=16)); x=torch.randint(0,256,(2,16)); logits,loss=m(x,x); assert logits.shape==(2,16,256); assert torch.isfinite(loss)

def test_context_limit():
 m=NexusLM(ModelConfig(dim=32,n_layers=1,n_heads=4,seq_len=8))
 try: m(torch.zeros((1,9),dtype=torch.long))
 except ValueError: return
 assert False,"Expected context length validation"
