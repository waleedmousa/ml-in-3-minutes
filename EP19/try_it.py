"""ML in 3 Minutes EP19 - linear vs logistic regression. 200 made-up days: humidity -> did it rain?"""
# pip install scikit-learn numpy
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

rng = np.random.default_rng(19)
humidity = rng.uniform(20, 100, 200).round()                    # percent
rain = (rng.random(200) < 1 / (1 + np.exp(-(humidity - 65) / 6))).astype(int)
X = humidity.reshape(-1, 1)
print(f"days: {len(rain)}   rainy days: {rain.sum()}")

line = LinearRegression().fit(X, rain)                           # a straight line through yes/no answers
curve = LogisticRegression(C=1e6, max_iter=5000).fit(X, rain)    # an S-curve through the same answers
print("humidity   straight line   S-curve")
for h in (20, 40, 65, 90, 100):
    print(f"   {h:3d}%      {line.predict([[h]])[0]*100:6.0f}%      {curve.predict_proba([[h]])[0, 1]*100:6.0f}%")
half = -curve.intercept_[0] / curve.coef_[0, 0]
print(f"S-curve crosses 50% at humidity {half:.0f}%")

# the job the straight line is good at: a number. sun hours -> afternoon temperature
sun = rng.uniform(0, 12, 200)
temp = 14 + 1.5 * sun + rng.normal(0, 1.5, 200)
t = LinearRegression().fit(sun.reshape(-1, 1), temp)
print(f"temperature line: {t.intercept_:.1f} + {t.coef_[0]:.1f} per hour of sun; 8 hours -> {t.predict([[8]])[0]:.0f} degrees")
