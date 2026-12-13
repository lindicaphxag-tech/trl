"""Conditional PPO gradient coefficient intervals and budgeted audit."""
import numpy as np
from scipy.special import logsumexp

def rounding_cell(x, dtype=np.float16):
    q=np.asarray(x,dtype=dtype)
    lo=np.nextafter(q,np.array(-np.inf,dtype=dtype)).astype(np.float64)
    hi=np.nextafter(q,np.array(np.inf,dtype=dtype)).astype(np.float64)
    q=q.astype(np.float64)
    if not np.all(np.isfinite([lo,hi,q])): raise ValueError("nonfinite rounding cell")
    return (lo+q)/2,(hi+q)/2

def active_region(a, low=.2, high=.2, dual=3., cap=20.):
    if not (0<low<1 and high>0 and dual>1+high and cap>max(-np.log1p(-low),np.log(dual),np.log1p(high))):
        raise ValueError("unsupported clip parameters")
    a=np.asarray(a,dtype=np.float64)
    return np.where(a>0,-cap,np.log1p(-low)),np.where(a>0,np.log1p(high),np.log(dual))

def coeff(d,a,**kw):
    l,u=active_region(a,**kw)
    d,a=np.broadcast_arrays(np.asarray(d,dtype=np.float64),np.asarray(a,dtype=np.float64))
    out=np.zeros_like(d);m=(d>l)&(d<u)&(a!=0)
    out[m]=-a[m]*np.exp(d[m]);return out

def coeff_interval(lo,hi,a,**kw):
    lo,hi,a=np.broadcast_arrays(*map(lambda x:np.asarray(x,dtype=np.float64),(lo,hi,a)))
    if np.any(lo>hi) or not np.all(np.isfinite([lo,hi,a])): raise ValueError("invalid interval")
    l,u=active_region(a,**kw)
    left,right=np.maximum(lo,l),np.minimum(hi,u)
    intersects=(left<=right)&(a!=0)
    g0=np.zeros_like(a);g1=g0.copy()
    g0[intersects]=-a[intersects]*np.exp(left[intersects]);g1[intersects]=-a[intersects]*np.exp(right[intersects])
    mn,mx=np.minimum(g0,g1),np.maximum(g0,g1)
    outside=(lo<=l)|(hi>=u)
    return np.where(outside,np.minimum(mn,0),mn),np.where(outside,np.maximum(mx,0),mx)

def select(lo,hi,norm,k):
    return np.argsort(-(hi-lo)*norm,kind="stable")[:k]

def bound(lo,hi,norm,chosen):
    width=np.array((hi-lo)*norm/2,copy=True);width[chosen]=0
    return width.sum()

def run():
    import json,itertools
    rng=np.random.default_rng(20261213)
    n=24000;v=32
    old=rng.normal(0,2,(n,v));new=old+rng.normal(0,.3,(n,v))
    old-=logsumexp(old,axis=1,keepdims=True);new-=logsumexp(new,axis=1,keepdims=True)
    ids=(rng.random(n)[:,None]>np.cumsum(np.exp(old),axis=1)).sum(1).clip(max=v-1)
    p=old[np.arange(n),ids];q=new[np.arange(n),ids]
    m=12000;p2=-rng.uniform(2,20,m);centers=rng.choice([np.log(.8),np.log(1.2),np.log(3)],m);q2=p2+centers+rng.normal(0,.004,m)
    a=rng.standard_t(4,n+m);norm=rng.lognormal(0,.7,n+m)
    results={}
    for name,pp,qq,aa,ww in [('categorical',p,q,a[:n],norm[:n]),('boundary_stress',p2,q2,a[n:],norm[n:])]:
      records={}
      for dtype in [np.float16,np.float32]:
        pl,ph=rounding_cell(pp,dtype);ql,qh=rounding_cell(qq,dtype)
        dl,dh=ql-ph,qh-pl;d=qq-pp;observed=qq.astype(dtype).astype(float)-pp.astype(dtype).astype(float)
        gl,gh=coeff_interval(dl,dh,aa);truth=coeff(d,aa);est=coeff(observed,aa)
        assert np.all((d>=dl)&(d<=dh));assert np.all((truth>=gl-1e-12)&(truth<=gh+1e-12))
        l,u=active_region(aa);amb=((dl<=l)&(dh>=l)|(dl<=u)&(dh>=u))&(aa!=0)
        wrong=(truth==0)!=(est==0)
        assert not np.any(wrong&~amb)
        rows=[];mid=(gl+gh)/2
        for frac in [.01,.05,.10,.25]:
          k=int(len(d)*frac)
          sets={'width':select(gl,gh,ww,k),'random':rng.choice(len(d),k,replace=False),'advantage':np.argsort(-np.abs(aa),kind='stable')[:k],'boundary':np.argsort(np.minimum(abs(observed-l),abs(observed-u)),kind='stable')[:k]}
          row={'budget':frac}
          for key,chosen in sets.items():
            error=np.abs(mid-truth)*ww;error[chosen]=0
            row[key]={'bound':float(bound(gl,gh,ww,chosen)),'actual_l1':float(error.sum()),'remaining_wrong_gate':int(wrong.sum()-wrong[chosen].sum())}
            assert row[key]['actual_l1']<=row[key]['bound']+1e-8
          assert row['width']['bound']<=min(row[key]['bound'] for key in sets)+1e-8
          rows.append(row)
        records[np.dtype(dtype).name]={'tokens':len(d),'interval_violations':0,'ambiguous':int(amb.sum()),'wrong_gate':int(wrong.sum()),'base_bound':float(bound(gl,gh,ww,np.array([],int))),'budgets':rows}
      results[name]=records
    for _ in range(300):
        g0=rng.normal(size=8);g1=g0+rng.random(8);w=rng.random(8);k=int(rng.integers(0,9));picked=select(g0,g1,w,k)
        oracle=min(bound(g0,g1,w,list(x)) for x in itertools.combinations(range(8),k))
        assert abs(bound(g0,g1,w,picked)-oracle)<1e-12
    for _ in range(100):
        lo=rng.uniform(-25,25,100);hi=lo+rng.uniform(0,5,100);a=rng.normal(size=100);g0,g1=coeff_interval(lo,hi,a)
        for t in np.linspace(0,1,21):
            g=coeff(lo+t*(hi-lo),a);assert np.all((g>=g0-1e-12)&(g<=g1+1e-12))
    results['validation']={'allocation_exhaustive_instances':300,'interval_grid_evaluations':210000,'seed':20261213}
    with open('results.json','w') as f:json.dump(results,f,indent=2)
    for name in ['categorical','boundary_stress']:
      for dt,r in results[name].items():
        print(name,dt,'ambiguous',r['ambiguous'],'wrong',r['wrong_gate'],'base',r['base_bound']);print('5%',r['budgets'][1])
if __name__=='__main__':run()
