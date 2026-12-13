"""Exact anchor observation narrows a bounded shared-offset uncertainty set."""
import numpy as np,json
from hybrid import envelope,point,limits

def update(d,a,w,e0,e1,lo,hi,j,obs):
    L=max(lo,obs-e1[j]);U=min(hi,obs-e0[j])
    if L>U:raise ValueError('inconsistent uncertainty model')
    mask=np.arange(len(d))!=j
    z=point(d[j]+obs,a[j],w[j],0.,0.,0.)
    return np.asarray(envelope(d[mask],a[mask],w[mask],e0[mask],e1[mask],L,U))+z,(L,U)

def main():
    rng=np.random.default_rng(20261213);rows=[];checks=0
    for i in range(400):
        n=32;d=rng.choice([np.log(.8),np.log(1.2),np.log(3),0],n)+rng.normal(0,.1,n);a=rng.normal(size=n);w=rng.normal(size=n);rad=rng.choice([.02,.1,.3]);e=rng.uniform(.01,1.,n)*rad;e0=-e;e1=e
        l,u=envelope(d,a,w,e0,e1,-rad,rad);delta=rng.uniform(-rad,rad);noise=rng.uniform(e0,e1);obs=delta+noise
        x=d+obs;g=sum(-ai*wi*np.exp(xi) if limits(ai)[0]<xi<limits(ai)[1] else 0 for xi,ai,wi in zip(x,a,w))
        widths=np.array([np.diff(point(di,ai,wi,el-rad,eh+rad,0.))[0] for di,ai,wi,el,eh in zip(d,a,w,e0,e1)])
        choices={'anchor':int(np.argmin(e1-e0)),'width':int(np.argmax(widths)),'random':int(rng.integers(n))};row={'initial':u-l}
        for k,j in choices.items():
            out,(L,U)=update(d,a,w,e0,e1,-rad,rad,j,obs[j]);assert L<=delta+1e-12 and U>=delta-1e-12
            assert out[0]<=g+1e-9 and out[1]>=g-1e-9;assert out[0]>=l-1e-8 and out[1]<=u+1e-8
            assert U-L<=min(2*rad,e1[j]-e0[j])+1e-12
            row[k]=float(out[1]-out[0]);row[k+'_shared']=float(U-L)/(2*rad);checks+=1
            m=np.arange(n)!=j;z=point(d[j]+obs[j],a[j],w[j],0.,0.,0.);base=np.asarray(envelope(d[m],a[m],w[m],e0[m],e1[m],-rad,rad))+z
            assert out[0]>=base[0]-1e-8 and out[1]<=base[1]+1e-8
            row[k+'_without_update']=float(base[1]-base[0])
        rows.append(row)
    s=sum(r['initial'] for r in rows);summary={k:sum(r[k] for r in rows)/s for k in rows[0] if k!='initial' and not k.endswith('_shared')};summary.update({k+'_mean_shared_ratio':float(np.mean([r[k+'_shared'] for r in rows])) for k in choices});summary['anchor_wins_vs_width']=sum(r['anchor']<r['width']-1e-9 for r in rows);summary['anchor_losses_vs_width']=sum(r['anchor']>r['width']+1e-9 for r in rows);res={'groups':len(rows),'tokens':len(rows)*n,'checks':checks,'summary':summary,'rows':rows};json.dump(res,open('anchor_results.json','w'),indent=2);print(summary)
if __name__=='__main__':main()
