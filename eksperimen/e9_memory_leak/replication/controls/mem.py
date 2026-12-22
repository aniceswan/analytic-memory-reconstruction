"""mem.py <base npz> <gamma> <out> : the attacker's memories R0, R1 and C, built with the BLAS thread count of the environment"""
import sys,os,numpy as np; from scipy.linalg import cho_factor,cho_solve; from attack import features
f,g,o=sys.argv[1],float(sys.argv[2]),sys.argv[3]; b=np.load(f,allow_pickle=False); E,ph,G=b["Femb"].astype(float),b["ph"],b["Wfe"].astype(float); y=np.load("y.npy"); D=G.shape[1]
def gram(X):
    A=np.zeros((D,D))
    for i in range(0,len(X),4000): F=features(X[i:i+4000],G,None); A+=F.T@F
    return A
A0,dA=gram(E[y<5]),gram(E[ph]); I=g*np.eye(D); R0=np.linalg.inv(A0+I); R0=(R0+R0.T)/2; R1=np.linalg.inv(A0+dA+I); R1=(R1+R1.T)/2
C=cho_solve(cho_factor(R1),cho_solve(cho_factor(R0),(R0-R1).T).T); C=(C+C.T)/2; l,U=np.linalg.eigh(C); r=int((l>3*max(-l[0],1e-13*l[-1])).sum())
F=features(E[ph],G,None); V=U[:,-r:]; q=np.linalg.norm(F-(F@V)@V.T,axis=1)/np.linalg.norm(F,axis=1)
print(os.path.basename(f)[:40],"g",g,"threads",os.environ.get("OMP_NUM_THREADS"),"Cerr %.1e"%(np.linalg.norm(C-dA)/np.linalg.norm(dA)),"rank",r,"off-span residual of true samples med %.1e max %.1e"%(np.median(q),q.max()),flush=True)
np.savez(o,R0=R0,R1=R1,C=C,E=E,ph=ph,G=G)
