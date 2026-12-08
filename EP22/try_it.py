"""ML in 3 Minutes EP22 - imbalanced data. 10,000 payments, 100 are fraud."""
# pip install scikit-learn numpy
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

X, y = make_classification(n_samples=200000, n_features=8, n_informative=5, weights=[0.99], class_sep=2.1, flip_y=0.0, random_state=22)
Xtr, ytr, Xr, yr = X[:100000], y[:100000], X[100000:], y[100000:]
rng = np.random.default_rng(22)
pick = np.concatenate([rng.choice(np.where(yr == 0)[0], 9900, replace=False), rng.choice(np.where(yr == 1)[0], 100, replace=False)])
Xt, yt = Xr[pick], yr[pick]
def report(name, pred):
    caught = int((pred[yt == 1] == 1).sum()); alarms = int((pred[yt == 0] == 1).sum())
    print(f"{name:22s} accuracy {(pred == yt).mean()*100:6.2f}%   fraud caught {caught:3d}/100   false alarms {alarms}")
report("always says 'fine'", np.zeros(len(yt), int))
report("trained the usual way", LogisticRegression(max_iter=3000).fit(Xtr, ytr).predict(Xt))
report("fraud mistakes weighted", LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xtr, ytr).predict(Xt))
