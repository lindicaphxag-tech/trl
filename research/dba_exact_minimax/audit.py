import numpy as np,json,time
from exact_anchor import Problem
from hybrid import envelope,point,limits
rng=np.random.default_rng(20261213);rows=[];checks=0;worst=0.;worst_grid=0.;start=time.perf_counter()
for i in range(240):
 n=int(rng.choice([8,12,16,32]));d=rng.choice([np.log(.8),np.log(1.2),np.log(3),0],n)+rng.normal(0,.12,n);a=rng.normal(size=n);w=rng.normal(size=n);rad=rng.choice([.03,.1,.3]);e0=-rng.uniform(.0,1.,n)*rad;e1=rng.uniform(.0,1.,n)*rad
 if i%5==0:e0[0]=e1[0]=0
 p=Problem(d,a,w,e0,e1,-rad,rad);j,s=p.solve();widths=np.array([np.diff(point(di,ai,wi,el-rad,eh+rad,0.))[0] for di,ai,wi,el,eh in zip(d,a,w,e0,e1)]);choices={'exact':j,'width':int(np.argmax(widths)),'narrow':int(np.argmin(e1-e0)),'random':int(rng.integers(n))};base=np.diff(envelope(d,a,w,e0,e1,-rad,rad))[0]
 row={'n':n,'base':float(base),'candidates':n,'exact':float(s[j])}
 for k,v in choices.items():row[k]=float(s[v])
 # Every candidate: compare finite event optimum with 257 grid observations.
 for v in range(n):
  z=np.linspace(-rad+e0[v],rad+e1[v],257);l,u=p.posterior(v,z);err=float(np.max(u-l)-s[v]);worst_grid=max(worst_grid,err);assert err<1e-8,(i,v,err);checks+=len(z)
 # Independent previous scalar envelope at 8 random observations per group.
 for v in rng.choice(n,4,replace=False):
  z=rng.uniform(-rad+e0[v],rad+e1[v],2);l,u=p.posterior(v,z);mask=np.arange(n)!=v
  for k,x in enumerate(z):
   t0=max(-rad,x-e1[v]);t1=min(rad,x-e0[v]);el,eh=np.array(envelope(d[mask],a[mask],w[mask],e0[mask],e1[mask],t0,t1))+point(d[v]+x,a[v],w[v],0,0,0);err=max(abs(el-l[k]),abs(eh-u[k]));worst=max(worst,err);assert err<1e-8,(i,v,err)
 rows.append(row)
base=sum(r['base'] for r in rows);summary={k:sum(r[k] for r in rows)/base for k in ['exact','width','narrow','random']};res={'groups':len(rows),'tokens':sum(r['n'] for r in rows),'candidate_scores':sum(r['n'] for r in rows),'grid_checks':checks,'max_grid_excess':worst_grid,'independent_checks':len(rows)*8,'max_independent_difference':worst,'summary':summary,'wins_vs_width':sum(r['exact']<r['width']-1e-8 for r in rows),'ties_vs_width':sum(abs(r['exact']-r['width'])<=1e-8 for r in rows),'seconds':time.perf_counter()-start,'rows':rows};json.dump(res,open('results.json','w'),indent=2);print({k:v for k,v in res.items() if k!='rows'})
