"""ML in 3 Minutes EP23 - bias, variance and regularization. 20 noisy points from one smooth curve."""
# pip install scikit-learn numpy
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge

rng = np.random.default_rng(38)
truth = lambda x: 2 * np.sin(1.5 * x)
x = np.sort(rng.uniform(0, 4, 20)); y = truth(x) + rng.normal(0, 0.35, 20)            # the 20 points we fit
xn = rng.uniform(0.05, 3.95, 500); yn = truth(xn) + rng.normal(0, 0.35, 500)         # 500 new points
miss = lambda m, a, b: float(np.sqrt(np.mean((m.predict(a.reshape(-1, 1)) - b) ** 2)))
def fit(deg, reg=None):
    return make_pipeline(PolynomialFeatures(deg), StandardScaler(), reg or LinearRegression()).fit(x.reshape(-1, 1), y)
print("fit                         miss on its 20 points   miss on 500 new points")
for name, m in (("straight line (degree 1)", fit(1)), ("gentle curve (degree 3)", fit(3)), ("wiggle monster (degree 15)", fit(15)), ("wiggle monster + penalty", fit(15, Ridge(alpha=0.05)))):
    print(f"{name:28s} {miss(m, x, y):8.2f} {miss(m, xn, yn):22.2f}")
