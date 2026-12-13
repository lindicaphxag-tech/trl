import math,json,torch
from probe import original,centered,metrics,reference
from pivot_probe import pivot
from pivot_vjp import stable

def run():
    rows=[]
    for n in [2,17,257]:
      for gap in [10,15,20,30,40,50,60,70,80]:
        x=torch.full((1,1,n),-float(gap));x[...,0]=0
        idx=torch.zeros(1,1,dtype=torch.long);w=torch.ones_like(idx,dtype=torch.float32)
        tail=(n-1)*math.exp(-gap);gold=-math.log1p(tail);ggold=tail/(1+tail)
        row={'v':n,'gap':gap,'ref':gold,'grad_ref':ggold}
        for name,fn in [('old',original),('centered',centered),('pivot_autodiff',pivot),('pivot_vjp',stable)]:
          y,g=metrics(fn,x,idx,w);a=float(y.item());b=float(g[0,0,0]);row[name]={'value':a,'grad':b,'value_rel_error':abs(a-gold)/abs(gold),'grad_rel_error':abs(b-ggold)/ggold}
        rows.append(row)
    for name in ('old','centered','pivot_autodiff','pivot_vjp'):
      print(name,'nonzero values',sum(r[name]['value']!=0 for r in rows),'nonzero grads',sum(r[name]['grad']!=0 for r in rows),'max value/grad rel',max(r[name]['value_rel_error'] for r in rows),max(r[name]['grad_rel_error'] for r in rows))
    rng=torch.Generator().manual_seed(8); checks=0; maxgrad=0.; maxval=0.
    for dtype in [torch.float32,torch.float64]:
      for v in [2,17,257,4096]:
        for k in [1,4]:
          for kind in ['random','ties','uniform']:
            x=torch.randn(3,5,v,generator=rng,dtype=dtype) if kind=='random' else torch.randint(-2,3,(3,5,v),generator=rng).to(dtype) if kind=='ties' else torch.zeros(3,5,v,dtype=dtype)
            idx=torch.randint(v,(3,5,k),generator=rng);w=torch.randn(idx.shape,generator=rng,dtype=dtype)
            a,ag=metrics(stable,x,idx,w);b,bg=metrics(reference,x,idx,w)
            torch.testing.assert_close(a.double(),b,rtol=2e-6,atol=2e-6);torch.testing.assert_close(ag,bg,rtol=2e-6,atol=2e-6);checks+=1
            maxgrad=max(maxgrad,float((ag-bg).abs().max()));maxval=max(maxval,float((a-b).abs().max()))
    gc=0;ggc=0
    for k in [1,3]:
      for seed in range(3):
        rng=torch.Generator().manual_seed(seed);x=torch.randn(1,2,5,dtype=torch.double,generator=rng,requires_grad=True);idx=torch.randint(5,(1,2,k),generator=rng)
        assert torch.autograd.gradcheck(lambda x:stable(x,idx),(x,));gc+=1
        assert torch.autograd.gradgradcheck(lambda x:stable(x,idx),(x,));ggc+=1
    print('normal value+grad checks',checks,'maxerr',maxval,maxgrad,'gradcheck',gc,'gradgradcheck',ggc)
    json.dump({'tail_cases':rows,'normal_checks':checks,'maxval':maxval,'maxgrad':maxgrad,'gradcheck':gc,'gradgradcheck':ggc},open('pivot_vjp_results.json','w'),indent=2)
if __name__=='__main__':run()
