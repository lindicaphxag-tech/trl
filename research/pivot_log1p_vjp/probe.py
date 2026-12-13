"""CPU arithmetic comparison, reconstructed from upstream fallback."""
import torch
import torch.nn.functional as F
torch.set_num_threads(1)

def original(logits,index):
    squeeze=index.ndim==logits.ndim-1
    if squeeze:index=index.unsqueeze(-1)
    selected=torch.gather(logits,-1,index)
    normalizer=torch.stack([torch.logsumexp(lg,dim=-1) for lg in logits])
    out=selected-normalizer.unsqueeze(-1)
    return out.squeeze(-1) if squeeze else out

def centered(logits,index):
    squeeze=index.ndim==logits.ndim-1
    if squeeze:index=index.unsqueeze(-1)
    rows=[]
    for lg, idx in zip(logits,index,strict=True):
        m=lg.detach().amax(dim=-1,keepdim=True)
        m=torch.where(torch.isfinite(m),m,0.)
        z=lg-m
        rows.append(z.gather(-1,idx)-torch.logsumexp(z,dim=-1,keepdim=True))
    out=torch.stack(rows)
    return out.squeeze(-1) if squeeze else out

def reference(logits,index):
    squeeze=index.ndim==logits.ndim-1
    if squeeze:index=index.unsqueeze(-1)
    r=F.log_softmax(logits.double(),dim=-1).gather(-1,index)
    return r.squeeze(-1) if squeeze else r

def metrics(fn,x,idx,weights):
    z=x.detach().requires_grad_(); y=fn(z,idx); g=torch.autograd.grad((y*weights).sum(),z)[0]; return y.detach(),g.detach()
