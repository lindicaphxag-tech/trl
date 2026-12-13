import numpy as np,json,time
from hybrid import envelope,oracle,point
rng=np.random.default_rng(20261213);rows=[];mxerr=0.;checks=0;ind_sum=0.;joint_sum=0.;pure_bad=0;strict=0
for i in range(1000):
    n=32;d=rng.choice([np.log(.8),np.log(1.2),np.log(3),0],n)+rng.normal(0,.1,n);a=rng.normal(size=n);w=rng.normal(size=n);rad=rng.choice([.01,.05,.1,.3]);e=rng.uniform(0,rad*rng.choice([0.,.1,.5,1.]),n);e0=-e;e1=e
    l,u=envelope(d,a,w,e0,e1,-rad,rad);ol,ou=oracle(d,a,w,e0,e1,-rad,rad);mxerr=max(mxerr,abs(l-ol),abs(u-ou));assert np.allclose([l,u],[ol,ou],atol=1e-9,rtol=1e-9),(i,l,u,ol,ou)
    il,iu=sum(point(di,ai,wi,el-rad,eh+rad,0.) for di,ai,wi,el,eh in zip(d,a,w,e0,e1));assert l>=il-1e-9 and u<=iu+1e-9
    pl,pu=envelope(d,a,w,np.zeros(n),np.zeros(n),-rad,rad);pure_bad+=int(l<pl-1e-9 or u>pu+1e-9)
    strict+=int(u-l<iu-il-1e-9);ind_sum+=iu-il;joint_sum+=u-l
    for x in rng.uniform(-rad,rad,10):
        z=sum(point(*r,x) for r in zip(d,a,w,e0,e1));assert l<=z[0]+1e-9 and u>=z[1]-1e-9;checks+=1
    rows.append({'i':i,'rad':rad,'max_local':float(e.max()),'joint_width':u-l,'ind_width':iu-il})
res={'groups':len(rows),'tokens':len(rows)*32,'oracle_max_abs_error':mxerr,'sample_checks':checks,'strictly_tighter':strict,'aggregate_width_ratio':joint_sum/ind_sum,'pure_shared_misses_hybrid_envelope':pure_bad,'rows':rows};json.dump(res,open('hybrid_results.json','w'),indent=2);print({k:v for k,v in res.items() if k!='rows'})
