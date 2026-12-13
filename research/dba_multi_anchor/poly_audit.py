import numpy as np,json,time
from multi import Multi
rng=np.random.default_rng(551);counts={};maxerr=0.;maxw=0.;start=time.perf_counter();rows=[]
def gen(n):
 d=rng.choice([np.log(.8),np.log(1.2),np.log(3),0],n)+rng.normal(0,.15,n);a=rng.normal(size=n);w=rng.normal(size=n);e0=-rng.uniform(0,.1,n);e1=rng.uniform(0,.1,n);return Multi(d,a,w,e0,e1,-.1,.1)
for i in range(100):
 p=gen(12)
 if i%5==0:p.e0[0]=p.e1[0]=0;p=Multi(*p.args,p.L,p.U)
 for k in (1,2,3,4,5):
  J=rng.choice(12,k,replace=False);s,z=p.fixed_score(J);f,o=p.polynomial_score(J);v=p.posterior_width(J,o)[0];maxerr=max(maxerr,abs(s-f));maxw=max(maxw,abs(f-v));assert abs(s-f)<1e-8 and abs(f-v)<1e-8,(i,k,s,f,v);counts[k]=counts.get(k,0)+1
for k in [2,4,6,8,10,16,32]:
 p=gen(64);J=rng.choice(64,k,replace=False);ts=[]
 for _ in range(3):
  t=time.perf_counter();f,o=p.polynomial_score(J);ts.append(time.perf_counter()-t)
 v=p.posterior_width(J,o)[0];assert abs(f-v)<1e-8
 old=None
 if k<=8:
  t=time.perf_counter();s,_=p.fixed_score(J);old=time.perf_counter()-t;assert abs(s-f)<1e-8
 rows.append({'k':k,'poly_seconds':float(np.median(ts)),'enumeration_seconds':old});print(rows[-1],flush=True)
res={'comparisons':counts,'max_score_error':maxerr,'max_witness_error':maxw,'timings':rows,'seconds':time.perf_counter()-start};json.dump(res,open('poly_results.json','w'),indent=2);print(res)
