
import sys,json,time,numpy as np
import fe2d as fe2d_new, beam_ep as beam_ep2
tag=sys.argv[1];Bl=float(sys.argv[2]);g=float(sys.argv[3]);Th=float(sys.argv[4])
b=beam_ep2.Beam(g=g,Bl=(Bl if Bl>0 else 6000.0),Theta=Th);P2=b.d0/5
tend=0.95*b.run()['t']
k=None if Bl<=0 else Bl**2/b.Lam/25.0
f=fe2d_new.FE(k=k,g=g);f.setload(P2)
if Th<1e8 and k is not None: f.tauy=Th*b.mupol/5
Bf=np.where(f.lay==1,1.0,g)[:,None]*np.ones((1,4))
def sect(u,chi):
    x=chi*f.nx;c0=int(np.floor(x+1e-9));cols=[c0-1,c0]
    e=f.strain(u)[:,:,0];P=[]
    for j in range(f.ny):
        for q in range(4):
            P.append(((j+0.5)*f.hy+f.gpy[q],np.mean([e[c*f.ny+j,q] for c in cols]),1 if j<f.jint else 2))
    P=np.array(P);out=[]
    for lay in (1,2):
        p=P[P[:,2]==lay];A=np.polyfit(p[:,0],p[:,1],1);out+=[A[1]/(-A[0])]
    kap=np.mean([-np.polyfit(P[P[:,2]==l][:,0],P[P[:,2]==l][:,1],1)[0] for l in (1,2)])
    return out+[kap]
def fib(chi):
    x=chi*f.nx;c0=int(np.floor(x+1e-9));cols=[c0-1,c0];r=[]
    for j in (0,f.jint):
        r.append(float(np.mean([f.om[c*f.ny+j,q] for c in cols for q in (0,1)])))
    return r
cap=0.999;t=0.0;hist=[];t0=time.time()
ctrl=np.where(f.col<=int(0.85*f.nx))[0]
while t<tend:
    u=f.solve();e=f.strain(u)[:,:,0];rate=Bf*np.maximum(e,0)**f.n
    rc=rate[ctrl].max();dt=min(0.012*0.99/rc,0.1/max(rate.max(),1e-30),tend-t+1e-12)
    hist.append((t,fib(0.7),sect(u,0.7),fib(0.5),sect(u,0.5)))
    om0=f.om.copy();f.om=np.minimum(om0+dt/2*rate,cap)
    u2=f.solve(False);e2=f.strain(u2)[:,:,0];rate2=Bf*np.maximum(e2,0)**f.n
    f.om=np.minimum(om0+dt*rate2,cap);t+=dt
    json.dump(dict(hist=hist,k=k,Bl=Bl,g=g,t=t,el=time.time()-t0),open(f'fe_{tag}.json','w'))
u=f.solve();hist.append((t,fib(0.7),sect(u,0.7),fib(0.5),sect(u,0.5)))
json.dump(dict(hist=hist,k=k,Bl=Bl,g=g,t=t,done=True,el=time.time()-t0),open(f'fe_{tag}.json','w'))
