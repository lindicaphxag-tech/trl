"""Observation-bin upper bound on worst-case posterior directional width."""
import json,numpy as np
from anchor import update
from hybrid import envelope,point,limits

def score(d,a,w,e0,e1,L,U,j,bins=8):
    mask=np.arange(len(d))!=j;edges=np.linspace(L+e0[j],U+e1[j],bins+1);worst=0.
    for x,y in zip(edges,edges[1:]):
        l=max(L,x-e1[j]);u=min(U,y-e0[j]);z=envelope(d[mask],a[mask],w[mask],e0[mask],e1[mask],l,u)
        Lk,Uk=limits(a[j]); h=max([abs(a[j]*w[j])*np.exp(k) for k in (Lk,Uk) if d[j]+x-2e-13<=k<=d[j]+y+2e-13]+[0.])
        worst=max(worst,z[1]-z[0]+h)
    return worst

def main():
    rng=np.random.default_rng(55);rows=[];checks=0
    for i in range(60):
        n=12;d=rng.choice([np.log(.8),np.log(1.2),np.log(3),0],n)+rng.normal(0,.12,n);a=rng.normal(size=n);w=rng.normal(size=n);rad=rng.choice([.03,.1,.3]);e=rng.uniform(.01,1,n)*rad;e0=-e;e1=e;L,U=-rad,rad
        b=envelope(d,a,w,e0,e1,L,U);sc=np.array([score(d,a,w,e0,e1,L,U,j) for j in range(n)]);widths=[np.diff(point(di,ai,wi,el-rad,eh+rad,0.))[0] for di,ai,wi,el,eh in zip(d,a,w,e0,e1)];choices={'minimax':int(np.argmin(sc)),'anchor':int(np.argmin(e)),'width':int(np.argmax(widths))};row={'initial':b[1]-b[0]}
        for k,j in choices.items():
            row[k+'_upper']=float(sc[j]);vals=[]
            for x in np.linspace(L+e0[j],U+e1[j],43)[1:-1]:
                out,_=update(d,a,w,e0,e1,L,U,j,x);v=out[1]-out[0];assert v<=sc[j]+1e-9;vals.append(v);checks+=1
            row[k+'_samplemax']=float(max(vals))
        rows.append(row)
    base=sum(r['initial'] for r in rows);res={'groups':len(rows),'checks':checks,'ratios':{k:sum(r[k] for r in rows)/base for k in rows[0] if k!='initial'},'rows':rows};print({k:v for k,v in res.items() if k!='rows'});json.dump(res,open('minimax_results.json','w'),indent=2)
if __name__=='__main__':main()
