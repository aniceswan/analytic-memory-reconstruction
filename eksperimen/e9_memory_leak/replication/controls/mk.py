import sys,os; HERE=os.path.abspath(os.path.join(os.path.dirname(__file__),"..","..")); sys.path.insert(0,HERE); s=sys.argv[1]
src=open(HERE+"/replicate_acil.py").read().split("def gram(ix)")[0].replace("os.path.abspath(__file__)","HERE+'/x'")
sys.argv=["x","fmnist","1","200","10","2048",s,"1","60"]; exec(src); np.savez("fresh_%s.npz"%s,Femb=E,ph=ph,Wfe=G); print(s,cl,ph[:3])
