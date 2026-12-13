import torch, math, time, json
import torch.nn.functional as F
from collections import defaultdict
torch.set_num_threads(1)
def old(x,i,t=1.):
 x=x/t if t!=1 else x
 return x.gather(-1,i)-torch.stack([torch.logsumexp(z,-1,keepdim=True) for z in x])
def centered(x,i,t=1.):
 x=x/t if t!=1 else x
 out=[]
 for z,j in zip(x,i,strict=True):
  m=z.detach().amax(-1,keepdim=True); m=torch.where(torch.isfinite(m),m,0.)
  y=z-m;out.append(y.gather(-1,j)-torch.logsumexp(y,-1,keepdim=True))
 return torch.stack(out)
def center_first(x,t):
 m=x.detach().amax(-1,keepdim=True);m=torch.where(torch.isfinite(m),m,0.)
 return (x-m)/t
class Recompute(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,i,t):
  ctx.save_for_backward(x,i);ctx.t=t
  return torch.stack([F.log_softmax(center_first(z,t),-1).gather(-1,j) for z,j in zip(x,i,strict=True)])
 @staticmethod
 def backward(ctx,g):
  x,i=ctx.saved_tensors;t=ctx.t
  out=[]
  for z,j,w in zip(x,i,g,strict=True):
   p=torch.softmax(center_first(z,t),-1)
   out.append((torch.zeros_like(z).scatter_add(-1,j,w)-p*w.sum(-1,keepdim=True))/t)
  return torch.stack(out),None,None
def recompute(x,i,t=1.):return Recompute.apply(x,i,t)
def ref(x,i,t=1.):return F.log_softmax(center_first(x.double(),t),-1).gather(-1,i)

def main():
 gen=torch.Generator().manual_seed(618);metrics=defaultdict(lambda:dict(n=0,bad_forward=0,bad_grad=0,max_f=0.,max_g=0.))
 for dtype in [torch.float32,torch.float64]:
  for v in [17,257,4096]:
   for offset in [0.,1e4,1e6,1e8]:
    for t in [.7,1.,2.3]:
     for k in [1,4]:
      x=(torch.randint(-4,5,(2,3,v),generator=gen)*8).to(dtype)+offset
      i=torch.randint(v,(2,3,k),generator=gen); w=torch.randn(i.shape,generator=gen,dtype=dtype)
      z=x.double().requires_grad_(); y=ref(z,i,t); g=torch.autograd.grad((y*w).sum(),z)[0]
      for name,fn in [('original',old),('centered',centered),('recompute',recompute),('native_center_first',lambda x,i,t:F.log_softmax(center_first(x,t),-1).gather(-1,i))]:
       u=x.clone().requires_grad_();a=fn(u,i,t); b=torch.autograd.grad((a*w).sum(),u)[0]; e=(a.double()-y).abs().max().item(); h=(b.double()-g).abs().max().item(); m=metrics[name];m['n']+=1;m['bad_forward']+=e>1e-4;m['bad_grad']+=h>1e-4;m['max_f']=max(m['max_f'],e);m['max_g']=max(m['max_g'],h)
 # duplicate indices, second derivatives
 x=torch.randn(2,3,7,dtype=torch.float64,requires_grad=True,generator=gen);i=torch.tensor([[[1,1,3]]*3]*2);t=.7
 checks={ 'gradcheck':torch.autograd.gradcheck(lambda z:recompute(z,i,t),(x,)), 'gradgradcheck':torch.autograd.gradgradcheck(lambda z:recompute(z,i,t),(x,))}
 # saved tensor additional storage (exclude inputs and aliases), not peak RSS
 x=torch.randn(4,128,32768,requires_grad=True,generator=gen);i=torch.randint(32768,(4,128,4),generator=gen)
 perf={}
 for name,fn in [('original',old),('centered',centered),('recompute',recompute),('native',lambda x,i,t:F.log_softmax(center_first(x,t),-1).gather(-1,i))]:
  stor={}; exclude={x.untyped_storage().data_ptr(),i.untyped_storage().data_ptr()}
  def pack(t):
   s=t.untyped_storage(); ptr=s.data_ptr()
   if ptr not in exclude:stor[ptr]=s.nbytes()
   return t
  with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):y=fn(x,i,1.)
  extra=sum(stor.values()); del y
  ts=[]
  for _ in range(4):
   t=time.perf_counter(); y=fn(x,i,1.);g=torch.autograd.grad(y.sum(),x)[0];ts.append(time.perf_counter()-t);del y,g
  perf[name]={'extra_saved_bytes':extra,'median_seconds':sorted(ts[1:])[1]}
 r=dict(torch=torch.__version__,metrics=metrics,checks=checks,perf=perf);print(json.dumps(r,indent=2));open('results.json','w').write(json.dumps(r,indent=2))
if __name__=='__main__':main()
