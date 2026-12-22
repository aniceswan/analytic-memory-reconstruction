"""t.py <base npz> <gamma> <plain|highs|white|whiten> <workers> <budget> [cap]"""
import sys, json, numpy as np, time
from scipy.linalg import cho_factor, cho_solve
import whitened_peel, parallel_peel
from attack import features, match
f,g,mode,wk,bud=sys.argv[1],float(sys.argv[2]),sys.argv[3],int(sys.argv[4]),float(sys.argv[5]); cap=float(sys.argv[6]) if len(sys.argv)>6 else .02
b=np.load(f,allow_pickle=False); E,ph,G=b["Femb"].astype(float),b["ph"],b["Wfe"].astype(float); n=len(ph); D=G.shape[1]
from_y=np.load(sys.argv[0].replace("t.py","y.npy")); base=np.where(from_y<5)[0]
def gram(X):
    A=np.zeros((D,D))
    for i in range(0,len(X),4000): F=features(X[i:i+4000],G,None); A+=F.T@F
    return A
A0,dA=gram(E[base]),gram(E[ph]); I=g*np.eye(D); R0=np.linalg.inv(A0+I); R0=(R0+R0.T)/2; R1=np.linalg.inv(A0+dA+I); R1=(R1+R1.T)/2
C=cho_solve(cho_factor(R1),cho_solve(cho_factor(R0),(R0-R1).T).T); C=(C+C.T)/2
if mode[:5]=="white": found,st=whitened_peel.peel(R0,R1,G,workers=wk,budget=bud,seed=1,known_n=n if mode=="whiten" else None)
else: found,st=parallel_peel.peel(C,G,None,tolcap=cap,workers=wk,budget=bud,seed=1,use_sla="ipm" if mode=="plain" else True)
nn=((found**2).sum(1)[:,None]+(E**2).sum(1)[None]-2*found@E.T).argmin(1); ok=len(set(nn[np.isin(nn,ph)].tolist())); e,_=match(E[ph],found)
print(f.split("/")[-1],"g",g,mode,"cap",cap,"Cerr %.1e"%(np.linalg.norm(C-dA)/np.linalg.norm(dA)),"CORRECT",ok,"WRONG",len(found)-ok,"med %.1e max %.1e"%(np.median(e),e.max()),{k:st[k] for k in ("rank","tol","left","seconds","stop","sum_residual","noise_level","trials")},st.get("found_per_tol"),flush=True)
