
import numpy as np
class Beam:
    def __init__(s,n=3,g=1.0,Theta=1e9,Bl=60.0,eta=0.2,gam=380/210,wst=0.99,N=240):
        s.n=n;s.g=g;s.Theta=Theta;s.Bl=Bl;s.eta=eta;s.gam=gam;s.wst=wst;s.N=N
        e=eta;G=gam
        s.p1=(G*e,1-e);s.p2=(G*e**2/2,(1-e**2)/2);s.p3=(G*e**3/3,(1-e**3)/3)
        P1=s.p1[0]+s.p1[1];P2=s.p2[0]+s.p2[1];P3=s.p3[0]+s.p3[1]
        s.d0=(P1*P3-P2**2)/P1;s.xi0=P2/P1
        s.mupol=G*e*(s.xi0-e/2)
        s.I=sum(s.p3[i]-s.p2[i]**2/s.p1[i] for i in (0,1))
        s.c=s.p2[1]/s.p1[1]-s.p2[0]/s.p1[0]
        s.Cb=1/s.p1[0]+1/s.p1[1];s.Lam=s.Cb+s.c**2/s.I
        s.Khat=Bl**2/s.Lam;s.Y=Theta*s.mupol
        u=np.arange(N+1)/N;s.x=(1-np.cos(np.pi*u))/2;dx=np.diff(s.x)
        A=np.zeros((N+1,N+1));B=np.zeros((N+1,N+1))
        for i in range(1,N+1):
            for j in range(i): A[i,j]+=dx[j]/2;A[i,j+1]+=dx[j]/2
        for i in range(N+1):
            for j in range(i,N): B[i,j]+=dx[j]/2;B[i,j+1]+=dx[j]/2
        s.A=A;s.B=B;s.cache={}
        s.e0=s.c*s.d0*s.x/s.I
    def H(s,xi,layer,j):
        m=s.n+j+1;e=s.eta;P=lambda z:np.maximum(z,0.0)**m
        return (P(xi)-P(xi-e))/m if layer==1 else (P(xi-e)-P(xi-1.0))/m
    def init(s):
        N=s.N;A,B=s.A,s.B;x=s.x
        P=np.zeros(N+1,bool)
        for it in range(60):
            Mx=np.eye(N+1)+s.Khat*s.Lam*B@A;rhs=s.Khat*B@s.e0
            Mx[P]=0;Mx[P,P]=0
            for i in np.where(P)[0]: Mx[i,i]=1
            rhs=rhs.copy();rhs[P]=s.Y
            tau=np.linalg.solve(Mx,rhs)
            Pn=tau>s.Y*(1+1e-12)
            if (Pn|P==P).all() and not (Pn&~P).any(): break
            P=P|Pn
        nu=A@tau;kap=(s.d0*x-s.c*nu)/s.I
        mu=np.where(kap>1e-14,nu/np.where(kap>1e-14,kap,1),0.0)
        y=np.zeros((6,N+1));y[0]=(mu+s.p2[0])/s.p1[0];y[1]=(s.p2[1]-mu)/s.p1[1];y[2]=kap;y[5]=nu
        e=kap*(y[1]-y[0]);sh=B@e
        spl=np.where(P,sh-s.Y/s.Khat,0.0);s.P0=P;return y,spl
    def lin(s,y):
        xi1,xi2,kap,q1,q2,nu=y;N=s.N;x=s.x
        kk=kap.copy();kk[0]=1.0;mu=nu/kk;u1=s.p1[0]-q1;u2=s.p1[1]-q2;K=kk**s.n
        sa=[s.gam*K*s.H(xi1,1,j) for j in range(3)];sb=[s.g*K*s.H(xi2,2,j) for j in range(3)]
        D=xi2-xi1;M=np.zeros((N+1,3,3));r0=np.zeros((N+1,3));r1=np.zeros((N+1,3))
        M[:,0,0]=u1;M[:,0,2]=mu/kk;r0[:,0]=sa[1];r1[:,0]=1/kk
        M[:,1,1]=u2;M[:,1,2]=-mu/kk;r0[:,1]=sb[1];r1[:,1]=-1/kk
        M[:,2,0]=kk*mu;M[:,2,1]=-kk*mu;M[:,2,2]=s.d0*np.maximum(x,1e-12)/kk-mu*D
        r0[:,2]=kk*(sa[2]+sb[2]);r1[:,2]=-D
        M[0]=np.eye(3);r0[0]=0;r1[0]=0
        f=np.linalg.solve(M,r0[:,:,None])[:,:,0];gq=np.linalg.solve(M,r1[:,:,None])[:,:,0]
        al=D*f[:,2]+kk*(f[:,1]-f[:,0]);be=D*gq[:,2]+kk*(gq[:,1]-gq[:,0]);al[0]=0;be[0]=0
        return f,gq,al,be,sa[0],sb[0]
    def rhs(s,y,spl):
        N=s.N;f,gq,al,be,s0a,s0b=s.lin(y)
        kap=y[2];e=kap*(y[1]-y[0]);e[0]=0;sh=s.B@e
        tau=s.Khat*(sh-spl);Y=s.Y
        P=(np.abs(tau)>=Y*(1-1e-9)) if Y<1e8 else np.zeros(N+1,bool)
        for it in range(30):
            m=(~P).astype(float);key=m.tobytes()
            if key not in s.cache:
                if len(s.cache)>300:s.cache.clear()
                s.cache[key]=s.A@(m[:,None]*s.B)
            AMB=s.cache[key]
            Ms=np.eye(N+1)-s.Khat*AMB*be[None,:];nud=np.linalg.solve(Ms,s.Khat*AMB@al)
            sd=s.B@(al+be*nud);ted=s.Khat*sd
            bad=P&(np.sign(tau)*ted<0)
            if not bad.any():break
            P=P&~bad
        spd=np.where(P,sd,0.0)
        yd=np.zeros_like(y)
        for k in range(3): yd[k]=f[:,k]+gq[:,k]*nud
        yd[3]=s0a;yd[4]=s0b;yd[5]=nud;yd[:,0]=0
        return yd,spd,P
    def rates(s,y,fib):
        kap=y[2];r=[kap[-1]**s.n*max(y[0,-1],0)**s.n, s.g*kap[-1]**s.n*max(y[1,-1]-s.eta,0)**s.n]
        for (chi,lay,psi) in fib:
            xi=np.interp(chi,s.x,y[0] if lay==1 else y[1]);ka=np.interp(chi,s.x,kap);B_=1.0 if lay==1 else s.g
            r.append(B_*ka**s.n*max(xi-psi,0)**s.n)
        return np.array(r)
    def run(s,rtol=0.003,fib=(),maxsteps=5000,record=None):
        y,spl=s.init();t=0.0;w=np.zeros(2+len(fib));steps=0;hist=[]
        while steps<maxsteps:
            k1,s1,P=s.rhs(y,spl);r=s.rates(y,fib)
            dt=rtol*s.wst/max(r[:2].max(),1e-300)
            k2,s2,_=s.rhs(y+dt/2*k1,spl+dt/2*s1);k3,s3,_=s.rhs(y+dt/2*k2,spl+dt/2*s2);k4,s4,_=s.rhs(y+dt*k3,spl+dt*s3)
            yn=y+dt/6*(k1+2*k2+2*k3+k4);spn=spl+dt/6*(s1+2*s2+2*s3+s4)
            ra=s.rates(y+dt/2*k1,fib);rb=s.rates(y+dt/2*k2,fib);rc=s.rates(y+dt*k3,fib)
            dw=dt/6*(r+2*ra+2*rb+rc*0+s.rates(yn,fib)) if False else dt/6*(r+2*ra+2*rb+s.rates(yn,fib))
            if (w[:2]+dw[:2]>=s.wst).any():
                fr=min((s.wst-w[i])/dw[i] for i in range(2) if w[i]+dw[i]>=s.wst)
                which=1+int(np.argmax([(s.wst-w[i])/dw[i] if w[i]+dw[i]>=s.wst else 9 for i in range(2)][::-1]==0)) if False else None
                lay=1 if (w[0]+dw[0]>=s.wst and (w[1]+dw[1]<s.wst or (s.wst-w[0])/dw[0]<=(s.wst-w[1])/dw[1])) else 2
                return dict(t=t+fr*dt,layer=lay,steps=steps,P=P,hist=hist)
            w+=dw;y=yn;spl=spn;t+=dt;steps+=1
            if getattr(s,'chirec',None) is not None: hist.append((t,w.copy(),[float(np.interp(s.chirec,s.x,y[k])) for k in (0,1,2)]))
            if record is not None and steps%record==0: hist.append((t,w.copy(),y[:,:].copy()))
        return dict(t=None,steps=steps,hist=hist)
