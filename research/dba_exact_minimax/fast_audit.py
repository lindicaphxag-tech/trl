import numpy as np,time,json
from exact_anchor import Problem,FastProblem
rng=np.random.default_rng(1213);err=0.;count=0;rows=[]
def generate(n):
 d=rng.choice([np.log(.8),np.log(1.2),np.log(3),0],n)+rng.normal(0,.12,n);a=rng.normal(size=n);w=rng.normal(size=n);rad=.1;e0=-rng.uniform(0,1,n)*rad;e1=rng.uniform(0,1,n)*rad;e0[0]=e1[0]=0
 return d,a,w,e0,e1,-rad,rad
for i in range(200):
 n=int(rng.choice([8,16,32,64]));args=generate(n);p=Problem(*args);f=FastProblem(*args);_,x=p.solve();_,y=f.solve();err=max(err,float(np.max(abs(x-y))));assert np.allclose(x,y,atol=1e-9,rtol=1e-9);count+=n
for n in [16,32,64,128,256,512]:
 args=generate(n);t=[];scores=[]
 for cls in [Problem,FastProblem]:
  samples=[]
  for k in range(3 if n<=256 else 1):
   start=time.perf_counter();p=cls(*args);_,s=p.solve();samples.append(time.perf_counter()-start)
  t.append(float(np.median(samples)));scores.append(s)
 assert np.allclose(*scores,atol=1e-8,rtol=1e-8);rows.append({'n':n,'direct_seconds':t[0],'fast_seconds':t[1],'speedup':t[0]/t[1]});print(rows[-1],flush=True)
res={'groups':200,'candidate_checks':count,'max_abs_score_error':err,'timings':rows};json.dump(res,open('fast_results.json','w'),indent=2);print(res)
