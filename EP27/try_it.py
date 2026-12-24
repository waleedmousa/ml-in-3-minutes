"""ML in 3 Minutes EP27 - K-means. 20,640 California neighborhoods, their locations and nothing else."""
# pip install scikit-learn numpy       (scikit-learn is only used to download the data)
import numpy as np
from sklearn.datasets import fetch_california_housing

P = fetch_california_housing().data[:, [7, 6]]                               # longitude, latitude. No names, no labels.

def kmeans(k, seed, log=False):
    rng = np.random.default_rng(seed)
    C = P[rng.choice(len(P), k, replace=False)].copy()                       # drop k pins on k random neighborhoods
    for rnd in range(1, 201):
        lab = np.argmin(((P[:, None, :] - C[None]) ** 2).sum(-1), 1)        # move one: join the nearest pin
        scatter = float(((P - C[lab]) ** 2).sum())                           # how scattered the groups are
        if log and rnd in (1, 2, 5, 10): print(f"   round {rnd:2d}: scatter {scatter:,.0f}")
        C2 = np.array([P[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])   # move two: walk to the middle
        if np.abs(C2 - C).max() < 1e-4: break                                # no pin moved: done
        C = C2
    return C, lab, scatter, rnd

print("neighborhoods:", len(P))
C, lab, scatter, rounds = kmeans(4, 24, log=True)
print(f"done after {rounds} rounds: scatter {scatter:,.0f}")
for j, c in enumerate(C): print(f"   pin at longitude {c[0]:.2f}, latitude {c[1]:.2f} with {(lab == j).sum():,} neighborhoods")

# the start matters: 20 different starting pins
runs = [kmeans(4, seed) for seed in range(20)]
finals = sorted(set(round(r[2]) for r in runs))
print("20 different starts,", len(finals), "different final maps. scatter:", ", ".join(f"{v:,}" for v in finals))
for v in finals: print(f"   scatter {v:,}: {sum(round(r[2]) == v for r in runs)} of 20 runs")

# the k is your problem: more pins always look tighter (best of 6 starts for each k)
best = {k: round(min(kmeans(k, seed)[2] for seed in range(6))) for k in range(1, 9)}
for k, v in best.items(): print(f"   {k} pins: scatter {v:,}")
print(f"from 1 pin to 2 the scatter shrinks {best[1] / best[2]:.1f} times; from 2 to 3 only {best[2] / best[3]:.1f} times")
