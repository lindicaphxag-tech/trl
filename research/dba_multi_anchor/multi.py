"""Finite-event fixed-subset minimax under scalar common offset model.
Real-arithmetic theorem; floating implementation, not directed rounding.
"""
import numpy as np
from itertools import product, combinations
from exact_anchor import Problem, point_batch
from hybrid import limits

class Multi(Problem):
    def _windows(self, keep, l, u):
        l,u=np.atleast_1d(l),np.atleast_1d(u)
        args=tuple(v[keep] for v in self.args)
        ll,lh=point_batch(*args,l);ul,uh=point_batch(*args,u)
        low=np.minimum(ll.sum(1),ul.sum(1));high=np.maximum(lh.sum(1),uh.sum(1))
        inc=(self.events[None,:]>=l[:,None]-1e-12)&(self.events[None,:]<=u[:,None]+1e-12)
        low=np.minimum(low,np.where(inc,self.event_low[:,keep].sum(1)[None,:],np.inf).min(1))
        high=np.maximum(high,np.where(inc,self.event_high[:,keep].sum(1)[None,:],-np.inf).max(1))
        return high-low
    def posterior_width(self, J, obs):
        J=np.asarray(J,dtype=int);z=np.atleast_2d(obs)
        l=np.maximum(self.L,np.max(z-self.e1[J],axis=1));u=np.minimum(self.U,np.min(z-self.e0[J],axis=1))
        if np.any(l>u+1e-12):raise ValueError('infeasible observations')
        l=np.clip(l,self.L,self.U);u=np.maximum(l,np.clip(u,self.L,self.U))
        keep=np.ones(len(self.d),bool);keep[J]=False
        width=self._windows(keep,l,u)
        for k,j in enumerate(J):
            al,ah=point_batch(self.d[j:j+1],self.a[j:j+1],self.w[j:j+1],np.zeros(1),np.zeros(1),z[:,k]);width+=(ah-al)[:,0]
        return width
    def fixed_score(self,J):
        J=np.asarray(J,dtype=int);keep=np.ones(len(self.d),bool);keep[J]=False
        if len(set(J))!=len(J) or not len(J):raise ValueError('distinct nonempty subset required')
        best=-np.inf;bestobs=None
        for states in product((0,1,2),repeat=len(J)):
            l,u=self.L,self.U;bonus=0.;free=[];obs=np.zeros(len(J))
            for k,(j,s) in enumerate(zip(J,states)):
                if s==0:free.append(k);continue
                z=limits(self.a[j])[s-1]-self.d[j];obs[k]=z
                l=max(l,z-self.e1[j]);u=min(u,z-self.e0[j]);bonus+=abs(self.a[j]*self.w[j])*np.exp(limits(self.a[j])[s-1])
            if l>u+1e-12:continue
            u=max(l,u)
            W=min([u-l]+[self.e1[J[k]]-self.e0[J[k]] for k in free]);right=max(l,u-W)
            x=np.unique(np.clip(np.r_[l,right,self.events,self.events-W],l,right));y=np.minimum(x+W,u)
            widths=self._windows(keep,x,y)+bonus;i=int(np.argmax(widths))
            if widths[i]>best:
                best=float(widths[i]);bestobs=obs.copy()
                for k in free:
                    j=J[k];bestobs[k]=(y[i]+self.e0[j]+x[i]+self.e1[j])/2
        return best,bestobs
    def solve_pairs(self):
        pairs=list(combinations(range(len(self.d)),2));s=np.array([self.fixed_score(j)[0] for j in pairs]);return pairs,s
    def polynomial_score(self,J):
        """Polynomial-size candidate windows; no enumeration of 3**k states."""
        J=np.asarray(J,dtype=int);keep=np.ones(len(self.d),bool);keep[J]=False
        if len(set(J))!=len(J) or not len(J):raise ValueError('distinct nonempty subset required')
        W=min(self.U-self.L,float(np.min(self.e1[J]-self.e0[J])))
        K=np.array([limits(self.a[j]) for j in J]);Z=K-self.d[J,None]
        left=Z-self.e1[J,None];right=Z-self.e0[J,None]
        B=np.unique(np.clip(np.r_[self.L,self.U,left.ravel(),right.ravel()],self.L,self.U))
        # Full-width windows: event boundaries of remaining gradients and kink bonuses.
        ev=np.r_[self.events,B];x=np.unique(np.clip(np.r_[ev,ev-W],self.L,max(self.L,self.U-W)));y=np.minimum(x+W,self.U)
        # Short maximal windows: both ends on active kink/domain boundaries.
        l,u=np.meshgrid(B,B,indexing='ij');mask=(u>=l)&(u-l<=W+1e-12)
        x=np.r_[x,l[mask]];y=np.r_[y,u[mask]]
        values=self._windows(keep,x,y)
        bonus=abs(self.a[J]*self.w[J])[:,None]*np.exp(K)
        feasible=(x[:,None,None]>=left[None,:,:]-1e-12)&(y[:,None,None]<=right[None,:,:]+1e-12)
        values+=np.where(feasible,bonus,0.).max(2).sum(1)
        i=int(np.argmax(values));obs=(y[i]+self.e0[J]+x[i]+self.e1[J])/2
        for j in range(len(J)):
            if np.any(feasible[i,j]):obs[j]=Z[j,np.argmax(np.where(feasible[i,j],bonus[j],-np.inf))]
        return float(values[i]),obs
