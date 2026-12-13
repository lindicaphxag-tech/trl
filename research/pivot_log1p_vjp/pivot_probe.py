"""Research-only log1p pivot normalization, finite logits only."""
import torch

def pivot(logits,index):
    squeeze=index.ndim==logits.ndim-1
    if squeeze:index=index.unsqueeze(-1)
    out=[]
    for lg,idx in zip(logits,index,strict=True):
        m,j=lg.max(-1,keepdim=True)
        z=lg-m
        tail=z.exp().scatter(-1,j,0.).sum(-1,keepdim=True)
        out.append(z.gather(-1,idx)-torch.log1p(tail))
    y=torch.stack(out)
    return y.squeeze(-1) if squeeze else y
