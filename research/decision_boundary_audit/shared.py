"""Shared additive log-ratio uncertainty: scalar directional gradient envelope."""
import numpy as np
from audit import active_region,coeff_interval

def shared_envelope(d,a,w,lo,hi):
    d,a,w=map(lambda x:np.asarray(x,dtype=np.longdouble),(d,a,w))
    lo,hi=np.longdouble(lo),np.longdouble(hi)
    l,u=active_region(a);l=l.astype(np.longdouble)-d;u=u.astype(np.longdouble)-d
    c=-a*w*np.exp(d+lo)
    events={}
    for i in range(len(d)):
        if a[i]==0:continue
        if lo<=l[i]<=hi:events.setdefault(l[i],[]).append((i,1))
        if lo<=u[i]<=hi:events.setdefault(u[i],[]).append((i,-1))
    total=np.sum(c[(l<lo)&(u>=lo)])
    mn=np.longdouble(np.inf);mx=-mn
    def update(x,y):
        nonlocal mn,mx
        mn=min(mn,x,y);mx=max(mx,x,y)
    for x in sorted(set(events)|{lo,hi}):
        es=events.get(x,[])
        exit_=sum((c[i] for i,s in es if s==-1),np.longdouble(0))
        base=total-exit_
        kmin=sum((min(0,c[i]) for i,s in es),np.longdouble(0))
        kmax=sum((max(0,c[i]) for i,s in es),np.longdouble(0))
        e=np.exp(x-lo);update(e*(base+kmin),e*(base+kmax))
        total=base+sum((c[i] for i,s in es if s==1),np.longdouble(0))
    return float(mn),float(mx)

def oracle(d,a,w,lo,hi):
    d,a,w=map(lambda x:np.asarray(x,dtype=np.longdouble),(d,a,w));l,u=active_region(a);l=l.astype(np.longdouble)-d;u=u.astype(np.longdouble)-d
    xs=np.unique(np.r_[lo,hi,l[(l>=lo)&(l<=hi)],u[(u>=lo)&(u<=hi)]])
    mn=np.inf;mx=-np.inf
    for x in xs:
        c=-a*w*np.exp(d+x);strict=(l<x)&(x<u);kink=(l==x)|(u==x)
        v=c[strict].sum();mn=min(mn,v+np.minimum(c[kink],0).sum());mx=max(mx,v+np.maximum(c[kink],0).sum())
    return float(mn),float(mx)

def run():
    import json
    rng=np.random.default_rng(1213);rows=[];maxerr=0.;checks=0
    for _ in range(1000):
        n=32;a=rng.normal(size=n);w=rng.normal(size=n);rad=rng.choice([.001,.01,.1,.3]);d=rng.choice([np.log(.8),np.log(1.2),np.log(3),0],n)+rng.normal(0,.1,n)
        x,y=shared_envelope(d,a,w,-rad,rad);ox,oy=oracle(d,a,w,-rad,rad)
        maxerr=max(maxerr,abs(x-ox),abs(y-oy));assert np.allclose([x,y],[ox,oy],atol=1e-11,rtol=1e-11)
        g0,g1=coeff_interval(d-rad,d+rad,a);il=np.minimum(g0*w,g1*w).sum();ih=np.maximum(g0*w,g1*w).sum();assert x>=il-1e-10 and y<=ih+1e-10
        if ih>il:rows.append((ih-il,y-x))
        checks+=1
    d=np.array([np.log1p(.2)]*2);a=np.ones(2);w=np.array([1.,-1.]);x,y=shared_envelope(d,a,w,0,0);assert np.allclose([x,y],[-1.2,1.2])
    z=np.array(rows);r=z[:,1]/z[:,0];res={'groups':checks,'tokens':checks*32,'oracle_max_abs_error':maxerr,'median_width_ratio':float(np.median(r)),'aggregate_width_ratio':float(z[:,1].sum()/z[:,0].sum()),'strictly_tighter':int((r<1-1e-10).sum()),'nonzero_independent_width':len(r),'simultaneous_kink_check':True};print(res);json.dump(res,open('shared_results.json','w'),indent=2)
if __name__=='__main__':run()
