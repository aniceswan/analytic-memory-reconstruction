"""par.py <mem npz> <plain|highs|white|whiten> <cap> <workers> <budget> [seed]"""
import sys,numpy as np, whitened_peel, parallel_peel
m,mode,cap,wk,bud=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]); sd=int(sys.argv[6]) if len(sys.argv)>6 else 1
z=np.load(m,allow_pickle=False); E,ph,G=z["E"],z["ph"],z["G"]; n=len(ph)
if mode[:5]=="white": F,st=whitened_peel.peel(z["R0"],z["R1"],G,workers=wk,budget=bud,seed=sd,known_n=n if mode=="whiten" else None)
else: F,st=parallel_peel.peel(z["C"],G,None,tolcap=cap,workers=wk,budget=bud,seed=sd,known_n=n if mode=="plainn" else None,use_sla=True if mode=="highs" else "ipm")
nn=((F**2).sum(1)[:,None]+(E**2).sum(1)[None]-2*F@E.T).argmin(1); ok=len(set(nn[np.isin(nn,ph)].tolist())); print("END",m,mode,"cap",cap,"seed",sd,"RIGHT,WRONG",(ok,len(F)-ok),st,flush=True)
