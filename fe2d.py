
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
class FE:
    def __init__(s,k=None,g=100.0,n=3,eta=0.2,gam=380/210,nu=0.3,L=10.0,nx=150,ny=30,wst=0.99,P2=None):
        s.g=g;s.n=n;s.eta=eta;s.gam=gam;s.nu=nu;s.nx=nx;s.ny=ny;s.wst=wst;s.k=k
        s.hx=(L/2)/nx;s.hy=1.0/ny;s.jint=int(round(eta*ny))
        nl=s.jint+1;nu_=ny-s.jint+1  # node rows lower / upper (interface duplicated)
        s.nl,s.nu_=nl,nu_
        nodes_l=np.arange((nx+1)*nl).reshape(nx+1,nl);off=(nx+1)*nl
        nodes_u=off+np.arange((nx+1)*nu_).reshape(nx+1,nu_)
        s.nn=off+(nx+1)*nu_
        ux=np.arange(s.nn);uy=s.nn+np.arange(s.nn)
        s.uy=uy.copy()
        # tie y dofs at interface
        for i in range(nx+1): s.uy[nodes_u[i,0]]=s.uy[nodes_l[i,nl-1]]
        s.ux=ux.copy()
        if k is None:
            for i in range(nx+1): s.ux[nodes_u[i,0]]=s.ux[nodes_l[i,nl-1]]
        s.nodes_l,s.nodes_u=nodes_l,nodes_u
        dofs=np.unique(np.concatenate([s.ux,s.uy]));s.map=-np.ones(2*s.nn,int);s.map[dofs]=np.arange(len(dofs));s.nd=len(dofs)
        # elements: (col i, row j) layer 1 rows 0..jint-1, layer 2 rows jint..ny-1
        el=[];lay=[]
        for i in range(nx):
            for j in range(ny):
                if j<s.jint: n4=[nodes_l[i,j],nodes_l[i+1,j],nodes_l[i+1,j+1],nodes_l[i,j+1]];lay.append(1)
                else:
                    jj=j-s.jint;n4=[nodes_u[i,jj],nodes_u[i+1,jj],nodes_u[i+1,jj+1],nodes_u[i,jj+1]];lay.append(2)
                el.append(n4)
        s.el=np.array(el);s.lay=np.array(lay);s.ne=len(el)
        s.col=np.repeat(np.arange(nx),ny);s.row=np.tile(np.arange(ny),nx)
        edof=np.zeros((s.ne,8),int)
        for a in range(4):
            edof[:,2*a]=s.map[s.ux[s.el[:,a]]];edof[:,2*a+1]=s.map[s.uy[s.el[:,a]]]
        s.edof=edof
        gp=1/np.sqrt(3);pts=[(-gp,-gp),(gp,-gp),(gp,gp),(-gp,gp)]
        D=np.array([[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]])/(1-nu**2)
        s.Kg=np.zeros((4,8,8));s.Bg=np.zeros((4,3,8));s.gpy=[];s.gpx=[]
        a_,b_=s.hx/2,s.hy/2
        for q,(xi,et) in enumerate(pts):
            dN=0.25*np.array([[-(1-et),(1-et),(1+et),-(1+et)],[-(1-xi),-(1+xi),(1+xi),(1-xi)]])
            dNx=dN[0]/a_;dNy=dN[1]/b_;B=np.zeros((3,8))
            B[0,0::2]=dNx;B[1,1::2]=dNy;B[2,0::2]=dNy;B[2,1::2]=dNx
            s.Bg[q]=B;s.Kg[q]=B.T@D@B*a_*b_;s.gpy.append(et*b_);s.gpx.append(xi*a_)
        s.gpy=np.array(s.gpy);s.gpx=np.array(s.gpx)
        s.E=np.where(s.lay==1,gam,1.0)
        s.om=np.zeros((s.ne,4))
        s.I=np.repeat(s.edof[:,:,None],8,2).ravel();s.J=np.repeat(s.edof[:,None,:],8,1).ravel()
        # springs
        if k is not None:
            rows=[];cols=[];vals=[]
            for i in range(nx+1):
                w=s.hx*(0.5 if i in (0,nx) else 1.0)*k
                a=s.map[s.ux[nodes_l[i,nl-1]]];b=s.map[s.ux[nodes_u[i,0]]]
                rows+= [a,b,a,b];cols+=[a,b,b,a];vals+=[w,w,-w,-w]
            s.Ksp=sp.coo_matrix((vals,(rows,cols)),shape=(s.nd,s.nd)).tocsr()
        else: s.Ksp=None
        s.tauy=None
        if k is not None:
            s.sa=np.array([s.map[s.ux[nodes_l[i,nl-1]]] for i in range(nx+1)]);s.sb=np.array([s.map[s.ux[nodes_u[i,0]]] for i in range(nx+1)])
            s.wi=np.array([s.hx*(0.5 if i in (0,nx) else 1.0) for i in range(nx+1)]);s.dp=np.zeros(nx+1);s.Pn=np.zeros(nx+1,bool)
    def assemble(s):
        fac=s.E[:,None]*(1-s.om)
        Ke=np.einsum('eg,gij->eij',fac,s.Kg)
        K=sp.coo_matrix((Ke.ravel(),(s.I,s.J)),shape=(s.nd,s.nd)).tocsr()
        return K+s.Ksp if s.Ksp is not None else K
    def setload(s,Pmid):
        s.f=np.zeros(s.nd);top=s.nodes_u[s.nx,s.nu_-1];s.f[s.map[s.uy[top]]]=-Pmid
        s.fixed=[s.map[s.uy[s.nodes_l[0,0]]]]+[s.map[s.ux[v]] for v in list(s.nodes_l[s.nx,:])+list(s.nodes_u[s.nx,:])]
        s.fixed=np.unique(s.fixed);s.free=np.setdiff1d(np.arange(s.nd),s.fixed)
    def solve_ep(s,commit=True):
        ks=s.k*s.wi;cap=s.tauy*s.wi;K0=s.assemble0();fr=s.free
        u=s.u_last.copy() if hasattr(s,'u_last') else np.zeros(s.nd)
        fn=np.linalg.norm(s.f[fr])
        for it in range(60):
            d=u[s.sa]-u[s.sb];F=np.clip(ks*(d-s.dp),-cap,cap)
            Q=np.zeros(s.nd);np.add.at(Q,s.sa,F);np.add.at(Q,s.sb,-F)
            r=(s.f-K0@u-Q)[fr];rn=np.linalg.norm(r)
            if rn<1e-9*fn: break
            kt=np.where(np.abs(ks*(d-s.dp))<cap,ks,1e-7*ks)
            rr=np.concatenate([s.sa,s.sb,s.sa,s.sb]);cc=np.concatenate([s.sa,s.sb,s.sb,s.sa]);vv=np.concatenate([kt,kt,-kt,-kt])
            K=K0+sp.coo_matrix((vv,(rr,cc)),shape=(s.nd,s.nd)).tocsr()
            du=spl.spsolve(K[fr][:,fr].tocsc(),r);u[fr]+=du
        s.last_iters=it;s.u_last=u.copy()
        if commit:
            d=u[s.sa]-u[s.sb];F=np.clip(ks*(d-s.dp),-cap,cap);s.dp=d-F/ks;s.Pn=np.abs(F)>=cap*(1-1e-9)
        return u
    def assemble0(s):
        fac=s.E[:,None]*(1-s.om);Ke=np.einsum('eg,gij->eij',fac,s.Kg)
        return sp.coo_matrix((Ke.ravel(),(s.I,s.J)),shape=(s.nd,s.nd)).tocsr()
    def solve(s,commit=True):
        if s.tauy is not None: return s.solve_ep(commit)
        return s.solve0()
    def solve0(s):
        K=s.assemble();Kf=K[s.free][:,s.free].tocsc()
        u=np.zeros(s.nd);u[s.free]=spl.spsolve(Kf,s.f[s.free]);return u
    def strain(s,u):
        ue=u[s.edof];return np.einsum('gci,ei->egc',s.Bg,ue)  # e,g,3
