"""ML in 3 Minutes EP21 - precision vs recall. 1,000 people in line, 50 are trouble."""
# pip install scikit-learn numpy
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

X, y = make_classification(n_samples=40000, n_features=8, n_informative=5, weights=[0.95], class_sep=2.2, flip_y=0.0, random_state=21)
model = LogisticRegression(max_iter=2000).fit(X[:20000], y[:20000])
rng = np.random.default_rng(21)
Xt, yt = X[20000:], y[20000:]
line = np.concatenate([rng.choice(np.where(yt == 0)[0], 950, replace=False), rng.choice(np.where(yt == 1)[0], 50, replace=False)])
score, truth = model.predict_proba(Xt[line])[:, 1], yt[line]
print("bouncer       stopped  really trouble  precision  recall  innocent stopped  trouble let in")
for name, th in (("strict", 0.90), ("normal", 0.50), ("paranoid", 0.02)):
    stop = score >= th
    tp = int((stop & (truth == 1)).sum()); fp = int((stop & (truth == 0)).sum())
    print(f"{name:9s} {th:4.2f}   {stop.sum():5d}   {tp:8d}       {tp/max(stop.sum(),1)*100:5.0f}%   {tp/50*100:5.0f}%   {fp:10d}   {50-tp:12d}")
