"""gamma 0.1: does the memory still hold all 200 samples? off-span residual of the true samples and of the closest non-members, S vs C coordinates, own rank vs known n"""
import sys,numpy as np; from scipy.linalg import cho_factor,cho_solve; from attack import features
f,g=sys.argv[1],float(sys.argv[2]); b=np.load(f,allow_pickle=False); E,ph,G=b["Femb"],b["ph"],b["Wfe"]; y=np.load("y.npy"); D=2048; n=len(ph)
A0=np.zeros((D,D)); X=E[y<5]
for i in range(0,len(X),4000): F=features(X[i:i+4000],G,None); A0+=F.T@F
F=features(E[ph],G,None); I=g*np.eye(D); R0=np.linalg.inv(A0+I); R0=(R0+R0.T)/2; R1=np.linalg.inv(A0+F.T@F+I); R1=(R1+R1.T)/2
Dd=R0-R1; S=R0@cho_solve(cho_factor(R1),Dd); S=(S+S.T)/2; l,U=np.linalg.eigh(S); rk=int((l>3*max(-l[0],1e-15*l[-1])).sum())
sv=np.linalg.svd(F,compute_uv=False); 
def r(B,Y): return np.linalg.norm(Y-(Y@B)@B.T,axis=1)/np.linalg.norm(Y,axis=1)
q=np.random.default_rng(0).choice(np.setdiff1d(np.arange(60000),ph),6000,replace=False); same=np.setdiff1d(np.where(np.isin(y,y[ph]))[0],ph); q=np.union1d(q,same)
Ym,Yn=F@R0,features(E[q],G,None)@R0
out=[f"{f} g {g} TRUE rank of phase {np.linalg.matrix_rank(F)} (sv min/max {sv[-1]/sv[0]:.1e}) | rank read from S {rk}"]
for nm,k in (("own rank",rk),("known n",n)):
    B=U[:,-k:]; a,c=r(B,Ym),r(B,Yn); top=np.sort(np.concatenate([a,c]))[n-1]; out.append(f"  {nm}: member resid med {np.median(a):.1e} max {a.max():.1e} | nonmember min {c.min():.1e} | members in top {n}: {(a<=top).sum()}")
print("\n".join(out))
