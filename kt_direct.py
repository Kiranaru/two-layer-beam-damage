import numpy as np

def kt_time(Th,g,n=3,eta=0.2,gam=380/210,wst=0.99,M=2000,n2=None,tmax=1e4):
    n2=n if n2 is None else n2
    e=eta;G=gam
    P1=G*e+1-e;P2=G*e**2/2+(1-e**2)/2;P3=G*e**3/3+(1-e**3)/3
    d0=(P1*P3-P2**2)/P1;xi0=P2/P1;mup=G*e*(xi0-e/2);nus=Th*mup
    psi1=(np.arange(M)+.5)/M*e;psi2=e+(np.arange(M)+.5)/M*(1-e);h1=e/M;h2=(1-e)/M
    w1=np.zeros(M);w2=np.zeros(M);wc=np.zeros(2)
    def solve(w1,w2):
        a1=(1-w1);a2=(1-w2)
        q01=a1.sum()*h1;q11=(a1*psi1).sum()*h1;q21=(a1*psi1**2).sum()*h1
        q02=a2.sum()*h2;q12=(a2*psi2).sum()*h2;q22=(a2*psi2**2).sum()*h2
        # unknowns k1,k2,kap
        A=np.array([[G*q01,0,-G*q11],[0,q02,-q12],[-G*q11,-q12,G*q21+q22]]);bb=np.array([nus,-nus,d0])
        k1,k2,kap=np.linalg.solve(A,bb);return k1,k2,kap
    def rates(w1,w2,wc):
        k1,k2,kap=solve(w1,w2)
        r1=np.maximum(k1-kap*psi1,0)**n;r2=g*np.maximum(k2-kap*psi2,0)**n2
        rc=np.array([max(k1,0)**n,g*max(k2-kap*e,0)**n2]);return r1,r2,rc,(k1,k2,kap)
    t=0;minx=1e9
    while t<tmax:
        r1,r2,rc,(k1,k2,kap)=rates(w1,w2,wc)
        minx=min(minx,k2/kap-k1/kap)
        rel=max((rc/(1-wc)).max(),(r1/(1-w1)).max(),(r2/(1-w2)).max())
        dt=0.01/rel
        w1p=np.minimum(w1+dt*r1,.999999);w2p=np.minimum(w2+dt*r2,.999999);wcp=np.minimum(wc+dt*rc,.999999)
        s1,s2,sc,_=rates(w1p,w2p,wcp)
        w1n=np.minimum(w1+dt/2*(r1+s1),.999999);w2n=np.minimum(w2+dt/2*(r2+s2),.999999);wcn=np.minimum(wc+dt/2*(rc+sc),.999999)
        if wcn.max()>=wst:
            f=(wst-wc.max())/(wcn.max()-wc.max());lay=int(np.argmax(wcn))
            # take the layer reaching first
            fr=[(wst-wc[i])/(wcn[i]-wc[i]) if wcn[i]>=wst else 9 for i in range(2)];lay=int(np.argmin(fr));f=min(fr)
            return t+f*dt,lay+1,minx
        w1,w2,wc=w1n,w2n,wcn;t+=dt


def ideal_time(g,n=3,eta=0.2,gam=380/210,wst=0.99,M=2000):
    e=eta;G=gam
    P1=G*e+1-e;P2=G*e**2/2+(1-e**2)/2;P3=G*e**3/3+(1-e**3)/3;d0=(P1*P3-P2**2)/P1
    psi1=(np.arange(M)+.5)/M*e;psi2=e+(np.arange(M)+.5)/M*(1-e);h1=e/M;h2=(1-e)/M
    w1=np.zeros(M);w2=np.zeros(M);wc=np.zeros(2)
    def rates(w1,w2):
        a1=1-w1;a2=1-w2
        q01=a1.sum()*h1;q11=(a1*psi1).sum()*h1;q21=(a1*psi1**2).sum()*h1
        q02=a2.sum()*h2;q12=(a2*psi2).sum()*h2;q22=(a2*psi2**2).sum()*h2
        A=np.array([[G*q01+q02,-(G*q11+q12)],[-(G*q11+q12),G*q21+q22]]);k,kap=np.linalg.solve(A,[0,d0])
        return np.maximum(k-kap*psi1,0)**n,g*np.maximum(k-kap*psi2,0)**n,np.array([max(k,0)**n,g*max(k-kap*e,0)**n])
    t=0
    while True:
        r1,r2,rc=rates(w1,w2);rel=max((rc/(1-wc)).max(),(r1/(1-w1)).max(),(r2/(1-w2)).max());dt=0.01/rel
        s1,s2,sc=rates(np.minimum(w1+dt*r1,.999999),np.minimum(w2+dt*r2,.999999))
        wcn=np.minimum(wc+dt/2*(rc+np.minimum(sc,1e300)),.999999)
        wcn=np.minimum(wc+dt/2*(rc+rates(np.minimum(w1+dt*r1,.999999),np.minimum(w2+dt*r2,.999999))[2]),.999999)
        w1n=np.minimum(w1+dt/2*(r1+s1),.999999);w2n=np.minimum(w2+dt/2*(r2+s2),.999999)
        if wcn.max()>=wst:
            fr=[(wst-wc[i])/(wcn[i]-wc[i]) if wcn[i]>=wst else 9 for i in range(2)];return t+min(fr)*dt,int(np.argmin(fr))+1
        w1,w2,wc=w1n,w2n,wcn;t+=dt

