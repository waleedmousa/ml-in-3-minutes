"""ML in 3 Minutes EP28 - PCA. Three columns of flower measurements, and the direction that keeps the most."""
# pip install scikit-learn numpy
import numpy as np
from sklearn.datasets import load_iris, load_digits
from sklearn.decomposition import PCA

iris = load_iris()
cols = [0, 2, 3]; F = iris.data[:, cols]                                     # 150 flowers: sepal length, petal length, petal width (cm)
names = [iris.feature_names[c] for c in cols]
Fc = F - F.mean(0)
total = Fc.var(0, ddof=1).sum()                                              # all the spread in the data
print("keep one original column:", " | ".join(f"{n} {100 * v / total:.1f}%" for n, v in zip(names, Fc.var(0, ddof=1))))

# PCA by hand: the directions where the cloud of dots is most spread out
w, v = np.linalg.eigh(np.cov(Fc.T)); order = np.argsort(w)[::-1]; w, v = w[order], v[:, order]
print("keep one new direction:  ", " | ".join(f"PC{i + 1} {100 * s:.1f}%" for i, s in enumerate(w / w.sum())))
pc1 = v[:, 0] * np.sign(v[1, 0])
print("PC1 is a blend of all three columns:", " + ".join(f"{a:.2f} x {n}" for a, n in zip(pc1, names)))
print("angle between PC1 and PC2: %.0f degrees" % np.degrees(np.arccos(abs(v[:, 0] @ v[:, 1]))))

# scale it up: handwritten digits, 64 numbers per image
digits = load_digits().data
cum = np.cumsum(PCA().fit(digits).explained_variance_ratio_)
print(f"digits: {digits.shape[0]:,} images, {digits.shape[1]} numbers each | new axes needed to keep 90%: {int(np.searchsorted(cum, .90)) + 1}")

# the trap: write one column in millimetres instead of centimetres
G = F.copy(); G[:, 0] *= 10
print(f"sepal length in millimetres: PC1 now claims {100 * PCA().fit(G).explained_variance_ratio_[0]:.1f}% and points almost straight along that one column")
Z = (F - F.mean(0)) / F.std(0)
print(f"after putting all three columns on the same scale: PC1 keeps {100 * PCA().fit(Z).explained_variance_ratio_[0]:.1f}%")
