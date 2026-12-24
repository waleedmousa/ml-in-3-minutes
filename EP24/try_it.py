"""ML in 3 Minutes EP24 - cross-validation. One decision tree, 569 patients, and the exam it happens to sit."""
# pip install scikit-learn numpy
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)                                   # 569 patients, benign or malignant
tree = lambda depth=3: DecisionTreeClassifier(max_depth=depth, random_state=0)

# one exam is a lottery ticket: hide a fifth of the patients, 200 different ways, same model every time
scores = []
for seed in range(200):
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, random_state=seed)
    scores.append(tree().fit(Xa, ya).score(Xb, yb) * 100)
scores = np.array(scores)
print(f"patients: {len(y)} | one exam hides {len(yb)} of them")
print(f"200 single exams, same model: lowest {scores.min():.1f}%  highest {scores.max():.1f}%  average {scores.mean():.1f}%")

# cross-validation: five groups, every patient sits the exam exactly once
folds = KFold(5, shuffle=True, random_state=24)
five = cross_val_score(tree(), X, y, cv=folds) * 100
print("five rounds:", "  ".join(f"{s:.1f}" for s in five), f"| average {five.mean():.1f}%")

# the same five exams for three different models, so nobody wins on luck
for name, depth in (("tiny tree (depth 1)", 1), ("medium tree (depth 3)", 3), ("big tree (no limit)", None)):
    s = cross_val_score(tree(depth), X, y, cv=folds) * 100
    print(f"{name:22s}", "  ".join(f"{v:.1f}" for v in s), f"| average {s.mean():.1f}%")
