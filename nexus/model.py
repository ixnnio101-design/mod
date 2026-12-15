import torch
from torch import nn
from torch.nn import functional as F
from nexus.config import ModelConfig

class CausalAttention(nn.Module):
    def __init__(self, c):
        super().__init__(); self.h=c.n_heads; self.d=c.dim//c.n_heads; self.qkv=nn.Linear(c.dim,3*c.dim,bias=False); self.proj=nn.Linear(c.dim,c.dim,bias=False); self.drop=c.dropout
    def forward(self,x):
        b,t,w=x.shape; q,k,v=self.qkv(x).view(b,t,3,self.h,self.d).permute(2,0,3,1,4).unbind(0)
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=self.drop if self.training else 0.0)
        return self.proj(y.transpose(1,2).contiguous().view(b,t,w))

class Block(nn.Module):
    def __init__(self,c):
        super().__init__(); self.n1=nn.LayerNorm(c.dim); self.attn=CausalAttention(c); self.n2=nn.LayerNorm(c.dim); self.ff=nn.Sequential(nn.Linear(c.dim,4*c.dim),nn.GELU(),nn.Linear(4*c.dim,c.dim)); self.drop=nn.Dropout(c.dropout)
    def forward(self,x): return x+self.drop(self.ff(self.n2(x))) if False else self._forward(x)
    def _forward(self,x):
        x=x+self.drop(self.attn(self.n1(x))); return x+self.drop(self.ff(self.n2(x)))

class NexusLM(nn.Module):
    def __init__(self,c: ModelConfig):
        super().__init__(); c.validate(); self.config=c; self.tok=nn.Embedding(c.vocab_size,c.dim); self.pos=nn.Embedding(c.seq_len,c.dim); self.blocks=nn.ModuleList([Block(c) for _ in range(c.n_layers)]); self.norm=nn.LayerNorm(c.dim); self.head=nn.Linear(c.dim,c.vocab_size,bias=False); self.head.weight=self.tok.weight; self.apply(self.init_weights)
    @staticmethod
    def init_weights(m):
        if isinstance(m,(nn.Linear,nn.Embedding)): nn.init.normal_(m.weight,0.0,0.02)
        if isinstance(m,nn.Linear) and m.bias is not None: nn.init.zeros_(m.bias)
    def forward(self,ids,targets=None):
        _,t=ids.shape
        if t>self.config.seq_len: raise ValueError("Input exceeds configured context length")
        p=torch.arange(t,device=ids.device); x=self.tok(ids)+self.pos(p)[None,:,:]
        for block in self.blocks: x=block(x)
        logits=self.head(self.norm(x)); loss=None
        if targets is not None: loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),targets.reshape(-1))
        return logits,loss
    @torch.inference_mode()
    def generate(self,ids,max_new_tokens=160,temperature=.8,top_k=40):
        if temperature<=0: raise ValueError("temperature must be positive")
        self.eval()
        for _ in range(max_new_tokens):
            logits,_=self(ids[:,-self.config.seq_len:]); logits=logits[:,-1,:]/temperature
            if top_k>0:
                vals,_=torch.topk(logits,min(top_k,logits.size(-1))); logits[logits<vals[:,-1,None]]=-float("inf")
            ids=torch.cat((ids,torch.multinomial(F.softmax(logits,dim=-1),1)),dim=1)
        return ids
