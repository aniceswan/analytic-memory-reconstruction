"""Why sigma_min is zero at n = 316 in results_phase.json although n + d = D still satisfies (13).
A neuron that is inactive for every sample of the phase gives a zero row in [G_P | -V], so it removes one equation:
the matrix can have full column rank only if n + d <= D - (dead neurons). Neurons that are active for only one
sample can make further rows redundant, so max(0, n + d - (D - dead)) is a lower bound on the nullity.
python3 identifiability_check.py  ->  results_identifiability.json   (about 20 s)"""
import numpy as np
from run import data, featmap, features, save

d, D = 196, 512
X = data(pool=True)[0]
G, c = featmap(d, D, seed=5)


def check(n, seed, k=4):
    Phi = features(X[np.random.default_rng(seed).choice(len(X), n, replace=False)], G, c)
    V = np.linalg.svd(Phi, full_matrices=False)[2].T
    null, smin = [], []
    for i in range(k):
        M = np.hstack([(G * (Phi[i] > 0)).T, -V])
        M /= np.linalg.norm(M, axis=0)
        s = np.linalg.svd(M, compute_uv=False)
        r = int((s > 1e-11).sum())
        null.append(n + d - r); smin.append(float(s[-1]) if n + d <= D else 0.0)
    dead = int((Phi.max(0) == 0).sum())
    return dict(n=n, seed=seed, dead=dead, nullity=null, lower_bound=max(0, n + d - (D - dead)), sigma_min=float(np.median(smin)))


rows = [dict(check(n, 1000 + n), draw="paper") for n in (280, 300, 316)]                 # the draws of run.py phase
rows += [dict(check(n, 9000 + t), draw="extra") for n in (314, 315, 316, 317, 318) for t in range(12)]
for r in rows:
    print(r)
v = [(x, r["lower_bound"]) for r in rows for x in r["nullity"]]
print("nullity >= lower bound:", all(a >= b for a, b in v), "| equal in", sum(a == b for a, b in v), "of", len(v), "matrices")
z = [r for r in rows if r["n"] == 316 and r["dead"] == 0]
print("n = 316 without dead neurons:", len(z), "draws, nullity", sorted({v for r in z for v in r["nullity"]}))
save("identifiability", rows)
