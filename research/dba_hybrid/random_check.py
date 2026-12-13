import numpy as np,json
from hybrid import envelope
rng=np.random.default_rng(721);count=0;worst=0.
for i in range(200):
    n=32;d=rng.uniform(-2,2,n);a=rng.normal(size=n);w=rng.normal(size=n);e0=-rng.uniform(0,.1,n);e1=rng.uniform(0,.1,n);l,u=envelope(d,a,w,e0,e1,-.25,.25)
    x=d[None,:]+rng.uniform(-.25,.25,(100,1))+rng.uniform(e0,e1,(100,n));r=np.exp(np.clip(x,-20,20));h=np.where(a>0,(x>-20)&(r<1.2),(r>.8)&(r<3));g=np.sum(-a*w*r*h,axis=1);assert np.all(g>=l-1e-10) and np.all(g<=u+1e-10);worst=max(worst,float(np.max(np.maximum(l-g,g-u))));count+=len(g)
print({'random_joint_realizations':count,'max_positive_violation':worst});json.dump({'random_joint_realizations':count,'max_positive_violation':worst},open('random_check.json','w'))
