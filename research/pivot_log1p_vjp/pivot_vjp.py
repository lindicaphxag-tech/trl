"""Finite-logit research prototype: pivot-excluded log1p + zero-sum VJP."""
import torch

class PivotLogSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, index):
        m,j=x.max(-1,keepdim=True)
        z=x-m
        tail=z.exp().scatter(-1,j,0.).sum(-1,keepdim=True)
        ctx.save_for_backward(x,index)
        return z.gather(-1,index)-torch.log1p(tail)
    @staticmethod
    def backward(ctx, g):
        x,index=ctx.saved_tensors
        m,j=x.max(-1,keepdim=True)
        z=x-m
        ex=z.exp().scatter(-1,j,0.)
        denom=1.+ex.sum(-1,keepdim=True)
        p=ex/denom
        dx=torch.zeros_like(x).scatter_add(-1,index,g)-g.sum(-1,keepdim=True)*p
        nonpivot=dx.scatter(-1,j,0.)
        # Shift invariance implies sum of logit gradients is exactly zero.
        # Recover pivot gradient from the other coordinates, rather than 1-p.
        dx=nonpivot.scatter(-1,j,-nonpivot.sum(-1,keepdim=True))
        return dx,None

def stable(logits,index):
    squeeze=index.ndim==logits.ndim-1
    if squeeze:index=index.unsqueeze(-1)
    out=torch.stack([PivotLogSoftmax.apply(x,i) for x,i in zip(logits,index,strict=True)])
    return out.squeeze(-1) if squeeze else out
