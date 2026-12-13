"""Shared + independent bounded log-ratio errors, scalar dual-clip PPO VJP.
Real arithmetic envelope, float64 implementation; not directed-rounded.
"""
import numpy as np

def limits(a):
    return (-20.,np.log1p(.2)) if a>0 else (np.log1p(-.2),np.log(3.))

def components(d,a,w,e0,e1,x):
    """At an interior x, return (exponential coefficient,constant) of min/max."""
    L,U=limits(a);lo=d+x+e0;hi=d+x+e1;c=-a*w
    small=(abs(c)*np.exp(d+e0),0.) if L<lo and hi<U else (0.,0.)
    big=(0.,0.) if hi<L or lo>U else ((abs(c)*np.exp(d+e1),0.) if hi<U else (0.,abs(c)*np.exp(U)))
    if c<0:return -np.array([big,small])
    return np.array([small,big])

def point(d,a,w,e0,e1,x):
    L,U=limits(a);lo=d+x+e0;hi=d+x+e1;c=-a*w
    # Tolerance only handles breakpoint arithmetic; conservative around ties.
    eps=2e-13
    small=abs(c)*np.exp(lo) if L+eps<lo and hi<U-eps else 0.
    big=0. if hi<L-eps or lo>U+eps else abs(c)*np.exp(min(hi,U))
    return np.array([-big,-small] if c<0 else [small,big])

def envelope(d,a,w,e0,e1,left,right):
    if left==right:
        y=sum(point(*r,left) for r in zip(d,a,w,e0,e1));return tuple(y)
    rows=list(zip(d,a,w,e0,e1));events={left:[],right:[]};total=np.zeros((2,2))
    for row in rows:
        di,ai,wi,el,eh=row;L,U=limits(ai)
        xs=sorted(set([left,right]+[v for v in [L-di-eh,L-di-el,U-di-eh,U-di-el] if left<v<right]))
        old=components(*row,(xs[0]+xs[1])/2);total+=old
        # At domain endpoints every token is affected, including endpoint kinks.
        events[left].append((row,old,old))
        for k in range(1,len(xs)-1):
            new=components(*row,(xs[k]+xs[k+1])/2);events.setdefault(xs[k],[]).append((row,old,new));old=new
        events[right].append((row,old,old))
    mn=np.inf;mx=-np.inf
    for x,items in sorted(events.items()):
        v=np.array([np.exp(x),1.]);before=total@v
        exact=before.copy();change=np.zeros((2,2))
        for row,old,new in items:
            exact+=point(*row,x)-old@v;change+=new-old
        total+=change;after=total@v
        mn=min(mn,before[0],after[0],exact[0]);mx=max(mx,before[1],after[1],exact[1])
    return mn,mx

def oracle(d,a,w,e0,e1,left,right):
    rows=list(zip(d,a,w,e0,e1));xs=[left,right]
    for di,ai,wi,el,eh in rows:
        L,U=limits(ai);xs.extend(v for v in [L-di-eh,L-di-el,U-di-eh,U-di-el] if left<v<right)
    vals=np.array([sum(point(*r,x) for r in rows) for x in set(xs)])
    return vals[:,0].min(),vals[:,1].max()
