"""Finite-event one-query minimax for scalar dual-clip gradient envelopes.
Real arithmetic argument; float64 diagnostic, not outward-rounded.
"""
import numpy as np
from hybrid import limits


def point_batch(d,a,w,e0,e1,x):
    """Rows are shared offsets; returns per-token signed coefficient bounds."""
    x=np.asarray(x,dtype=float).reshape(-1,1)
    low=np.where(a>0,-20.,np.log(.8)); high=np.where(a>0,np.log(1.2),np.log(3.))
    lo=d+x+e0; hi=d+x+e1; c=-a*w; eps=2e-13
    small=np.where((lo>low+eps)&(hi<high-eps),abs(c)*np.exp(np.minimum(lo,high)),0.)
    big=np.where((hi<low-eps)|(lo>high+eps),0.,abs(c)*np.exp(np.minimum(hi,high)))
    return np.where(c<0,-big,small),np.where(c<0,-small,big)

class Problem:
    def __init__(self,d,a,w,e0,e1,L,U):
        self.d,self.a,self.w,self.e0,self.e1=map(lambda x:np.asarray(x,dtype=float),(d,a,w,e0,e1));self.L=float(L);self.U=float(U)
        assert self.L<=self.U and np.all(self.e0<=self.e1)
        lo=np.where(self.a>0,-20.,np.log(.8));hi=np.where(self.a>0,np.log(1.2),np.log(3.))
        self.events=np.unique(np.clip(np.r_[L,U,lo-self.d-self.e0,lo-self.d-self.e1,hi-self.d-self.e0,hi-self.d-self.e1],L,U))
        self.event_low,self.event_high=point_batch(*self.args,self.events)
    @property
    def args(self):return self.d,self.a,self.w,self.e0,self.e1
    def posterior(self,j,z):
        z=np.asarray(z,dtype=float).reshape(-1)
        l=np.maximum(self.L,z-self.e1[j]);u=np.minimum(self.U,z-self.e0[j]);tol=1e-12
        if np.any(l>u+tol):raise ValueError('infeasible observation')
        # Resolve endpoint roundoff by including the domain boundary.
        l=np.clip(l,self.L,self.U);u=np.clip(u,self.L,self.U);u=np.maximum(l,u)
        keep=np.arange(len(self.d))!=j
        args=tuple(v[keep] for v in self.args)
        ll,lh=point_batch(*args,l);ul,uh=point_batch(*args,u)
        low=np.minimum(ll.sum(1),ul.sum(1)); high=np.maximum(lh.sum(1),uh.sum(1))
        included=(self.events[None,:]>=l[:,None]-tol)&(self.events[None,:]<=u[:,None]+tol)
        el=self.event_low[:,keep].sum(1);eh=self.event_high[:,keep].sum(1)
        low=np.minimum(low,np.where(included,el[None,:],np.inf).min(1));high=np.maximum(high,np.where(included,eh[None,:],-np.inf).max(1))
        al,ah=point_batch(self.d[j:j+1],self.a[j:j+1],self.w[j:j+1],np.zeros(1),np.zeros(1),z)
        return low+al[:,0],high+ah[:,0]
    def observations(self,j):
        a=self.L+self.e0[j];b=self.U+self.e1[j];k=np.array(limits(self.a[j]))-self.d[j]
        return np.unique(np.clip(np.r_[a,b,self.events+self.e0[j],self.events+self.e1[j],k],a,b))
    def score(self,j):
        z=self.observations(j);l,u=self.posterior(j,z);i=np.argmax(u-l);return float((u-l)[i]),float(z[i]),len(z)
    def solve(self):
        scores=np.array([self.score(j)[0] for j in range(len(self.d))]);return int(np.argmin(scores)),scores

class RangeQuery:
    def __init__(self,values,minimum=True):
        self.op=np.minimum if minimum else np.maximum;self.neutral=np.inf if minimum else -np.inf
        self.levels=[np.asarray(values)];n=len(values);k=1
        while 2*k<=n:
            p=self.levels[-1];self.levels.append(self.op(p[:-k],p[k:]));k*=2
        self.table=np.full((len(self.levels),n),self.neutral)
        for j,v in enumerate(self.levels):self.table[j,:len(v)]=v
    def query(self,l,r):
        # Half-open [l,r). Empty query has neutral value.
        size=r-l;valid=size>0;k=np.floor(np.log2(np.maximum(size,1))).astype(int);off=1<<k
        l=np.minimum(l,self.table.shape[1]-1);r=np.maximum(r-off,0)
        return np.where(valid,self.op(self.table[k,l],self.table[k,r]),self.neutral)

class FastProblem(Problem):
    def __init__(self,*args):
        super().__init__(*args)
        from hybrid import components
        m=(self.events[:-1]+self.events[1:])/2
        # Compute the coefficient of exp(x) and constant for each token on
        # each open cell. Vectorized version of hybrid.components.
        d,a,w,e0,e1=self.args;x=m[:,None];L=np.where(a>0,-20.,np.log(.8));U=np.where(a>0,np.log(1.2),np.log(3.));lo=d+x+e0;hi=d+x+e1;c=-a*w
        small=np.where((L<lo)&(hi<U),abs(c)*np.exp(d+e0),0.);big_exp=np.where((hi>=L)&(lo<=U)&(hi<U),abs(c)*np.exp(d+e1),0.);big_const=np.where((hi>=L)&(lo<=U)&(hi>=U),abs(c)*np.exp(U),0.)
        self.coeff_low=np.stack([np.where(c<0,-big_exp,small),np.where(c<0,-big_const,0.)],axis=-1)
        self.coeff_high=np.stack([np.where(c<0,-small,big_exp),np.where(c<0,0.,big_const)],axis=-1)
        self.totals=[x.sum(1) for x in [self.event_low,self.event_high,self.coeff_low,self.coeff_high]]
    def posterior(self,j,z):
        if len(self.events)==1:return super().posterior(j,z)
        z=np.asarray(z,dtype=float).reshape(-1);l=np.maximum(self.L,z-self.e1[j]);u=np.minimum(self.U,z-self.e0[j]);tol=1e-12
        if np.any(l>u+tol):raise ValueError('infeasible observation')
        l=np.clip(l,self.L,self.U);u=np.maximum(l,np.clip(u,self.L,self.U))
        el,eh,cl,ch=[v-x[:,j] for v,x in zip(self.totals,[self.event_low,self.event_high,self.coeff_low,self.coeff_high])]
        i=np.searchsorted(self.events,l-tol,'left');k=np.searchsorted(self.events,u+tol,'right');low=RangeQuery(el).query(i,k);high=RangeQuery(eh,False).query(i,k)
        # Use the formula for the open cell at moving endpoints; exact kink
        # values are covered by the inclusive event range query.
        for x in [l,u]:
            t=np.clip(np.searchsorted(self.events,x,'right')-1,0,len(self.events)-2)
            low=np.minimum(low,cl[t,0]*np.exp(x)+cl[t,1]);high=np.maximum(high,ch[t,0]*np.exp(x)+ch[t,1])
        al,ah=point_batch(self.d[j:j+1],self.a[j:j+1],self.w[j:j+1],np.zeros(1),np.zeros(1),z)
        return low+al[:,0],high+ah[:,0]
