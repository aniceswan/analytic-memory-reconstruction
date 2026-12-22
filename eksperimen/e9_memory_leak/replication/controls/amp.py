import sys,numpy as np; from attack import features
b=np.load(sys.argv[1]); E,ph,G=b["Femb"],b["ph"],b["Wfe"]; y=np.load("y.npy"); D=2048; A=np.zeros((D,D)); X=E[y<5]
for i in range(0,len(X),4000): F=features(X[i:i+4000],G,None); A+=F.T@F
F=features(E[ph],G,None); I=10*np.eye(D); M0=A+I; M1=M0+F.T@F; R0=np.linalg.inv(M0); n=lambda m: np.linalg.norm(m,2)
print("||R1^-1|| %.1e ||R0^-1|| %.1e  ||R0 R1^-1|| %.1e  ||R0|| %.1e"%(n(M1),n(M0),n(R0@M1),n(R0)))
