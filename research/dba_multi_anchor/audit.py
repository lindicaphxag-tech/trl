import numpy as np,json,time
from multi import Multi
from hybrid import envelope,point
rng=np.random.default_rng(20261213);rows=[];checks=0;single=0;witnesses=0;err=0.;excess=0.;start=time.perf_counter()
for i in range(100):
 n=int(rng.choice([6,8,12]));d=rng.choice([np.log(.8),np.log(1.2),np.log(3),0],n)+rng.normal(0,.12,n);a=rng.normal(size=n);w=rng.normal(size=n);rad=rng.choice([.03,.1,.3]);e0=-rng.uniform(0,1,n)*rad;e1=rng.uniform(0,1,n)*rad
 if i%4==0:e0[0]=e1[0]=0
 p=Multi(d,a,w,e0,e1,-rad,rad);j,single_scores=p.solve()
 for k in range(n):
  v,z=p.fixed_score([k]);err=max(err,abs(v-single_scores[k]));assert abs(v-single_scores[k])<1e-8;single+=1
 pairs,s=p.solve_pairs();base=np.diff(envelope(d,a,w,e0,e1,-rad,rad))[0];widths=[np.diff(point(di,ai,wi,el-rad,eh+rad,0.))[0] for di,ai,wi,el,eh in zip(d,a,w,e0,e1)];greedy=np.argmin([v if j in pair else np.inf for pair,v in zip(pairs,s)]);row={'n':n,'base':float(base),'single':float(single_scores[j]),'optimal_pair':float(s.min()),'greedy_pair':float(s[greedy]),'width_pair':float(s[pairs.index(tuple(sorted(np.argsort(widths)[-2:])))]),'narrow_pair':float(s[pairs.index(tuple(sorted(np.argsort(e1-e0)[:2])))]),'random_pair':float(rng.choice(s))}
 for pair,v in zip(pairs,s):
  score,z=p.fixed_score(pair);actual=p.posterior_width(pair,z)[0];err=max(err,abs(v-actual));assert abs(v-actual)<1e-8,(i,pair,v,actual,z);witnesses+=1
  delta=rng.uniform(-rad,rad,(128,1));obs=delta+rng.uniform(e0[list(pair)],e1[list(pair)],(128,2));x=p.posterior_width(pair,obs);excess=max(excess,float(x.max()-v));assert np.all(x<=v+1e-8);checks+=len(x)
 rows.append(row)
 if i%20==0:print('group',i,flush=True)
base=sum(r['base'] for r in rows);res={'groups':len(rows),'single_checks':single,'pair_witnesses':witnesses,'random_joint_observations':checks,'max_witness_or_single_error':err,'max_observation_excess':excess,'ratios':{k:sum(r[k] for r in rows)/base for k in rows[0] if k not in ('n','base')},'strict_wins_vs_greedy':sum(r['optimal_pair']<r['greedy_pair']-1e-8 for r in rows),'strict_wins_vs_width':sum(r['optimal_pair']<r['width_pair']-1e-8 for r in rows),'seconds':time.perf_counter()-start,'rows':rows};print({k:v for k,v in res.items() if k!='rows'});json.dump(res,open('results.json','w'),indent=2)
