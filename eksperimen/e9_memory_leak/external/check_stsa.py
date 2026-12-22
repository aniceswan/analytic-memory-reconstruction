"""Recount every STSA result from the saved vectors: nearest neighbour among all 50,000 CIFAR-100 training embeddings.
   python3 check_stsa.py   (needs the embeddings of feats.py)"""
import sys,glob,os,json,numpy as np
B=os.path.expanduser("~/.local/share/algeo-audit"); E=np.concatenate([np.load(f"{B}/emb_r18_{i}.npy",allow_pickle=False) for i in range(4)]).astype(float); tot=[0,0]; mm=[]
y=np.fromfile(f"{B}/cifar/cifar-100-binary/train.bin",np.uint8).reshape(-1,3074)[:,1]
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)),"stsa_*.npz"))):
    z=np.load(f,allow_pickle=False); X,ph=z["found"],z["ids"]
    if not len(X): print(os.path.basename(f).ljust(24),"nothing accepted before its time limit"); continue
    d=(X**2).sum(1)[:,None]+(E**2).sum(1)-2*X@E.T; nn=d.argmin(1); ok=np.isin(nn,ph); u=len(set(nn[ok])); own=np.linalg.norm(X-E[nn],axis=1); 
    oth=np.array([np.linalg.norm(E-E[i],axis=1)[np.arange(50000)!=i].min() for i in nn]); r=oth/own; nm=os.path.basename(f); s=json.load(open(f[:-3]+"json"))
    print(nm.ljust(24),s["precision"],"classes",len(set(y[ph])),"correct",u,"/",len(ph),"wrong",len(X)-u,"min/med margin %.0f / %.1e"%(r.min(),np.median(r)),"ids" if len(ph)<4 else "",ph.tolist() if len(ph)<4 else "")
    if s["precision"]=="f32" and 20<=len(ph)<=200: tot[0]+=u; tot[1]+=len(ph); mm+=r.tolist()
print("TOTAL f32 n = 20 to 200:",tot,"margin min %.0f median %.1e, share >1e5: %.2f"%(min(mm),np.median(mm),np.mean(np.array(mm)>1e5)))
