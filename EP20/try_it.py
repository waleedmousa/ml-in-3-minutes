"""ML in 3 Minutes EP20 - train, validation, test. Two ways a score lies."""
# pip install scikit-learn numpy
import numpy as np
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier

# Lie 1: the memoriser. Score it on the questions it studied.
X, y = make_classification(n_samples=2000, n_features=10, n_informative=4, flip_y=0.15, random_state=20)
Xtr, ytr, Xte, yte = X[:1000], y[:1000], X[1000:], y[1000:]
tree = DecisionTreeClassifier(random_state=0).fit(Xtr, ytr)
print(f"memoriser: studied questions {tree.score(Xtr, ytr)*100:.0f}%   new questions {tree.score(Xte, yte)*100:.0f}%")

# Lie 2: peeking. 500 'models' that only flip coins, judged on one 100-question test.
rng = np.random.default_rng(20)
answers = rng.integers(0, 2, 100)
guesses = rng.integers(0, 2, (500, 100))
scores = (guesses == answers).mean(axis=1) * 100
best = scores.argmax()
fresh = rng.integers(0, 2, 100)                      # a brand new 100-question test
print(f"500 coin-flippers: best on the test {scores[best]:.0f}%   average {scores.mean():.0f}%")
print(f"same 'best' model on a fresh test: {(rng.integers(0, 2, 100) == fresh).mean()*100:.0f}%")
print("split of 1,000 rows at 70/15/15:", 700, 150, 150)
