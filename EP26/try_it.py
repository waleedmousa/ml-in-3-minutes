"""ML in 3 Minutes EP26 - bagging vs boosting. 100 trees guess California house prices, as a jury and as a relay."""
# pip install scikit-learn numpy       (the relay with 1,000 runners takes about a minute)
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

d = fetch_california_housing(); X, y = d.data, d.target                      # 20,640 neighborhoods; y = median house value in $100,000s
Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.25, random_state=12)
off = lambda p: float(np.sqrt(np.mean((p - yb) ** 2)))                       # typical miss on houses the model never saw
usd = lambda v: f"${round(v * 1000) * 100:,}"
print("neighborhoods:", len(X), "| train", len(Xa), "| test", len(Xb))
print("one tree alone: off by", usd(off(DecisionTreeRegressor(random_state=0).fit(Xa, ya).predict(Xb))))

# team one, the jury (bagging): every tree gets its own random draw with repeats, grows huge, and they average
forest = RandomForestRegressor(n_estimators=100, random_state=12, n_jobs=2).fit(Xa, ya)
total = np.zeros(len(yb))
for i, t in enumerate(forest.estimators_, 1):
    total += t.predict(Xb)
    if i in (1, 10, 100): print(f"jury of {i:3d}: off by {usd(off(total / i))}")
print("leaves per jury tree, on average:", int(np.mean([t.get_n_leaves() for t in forest.estimators_])))

# team two, the relay (boosting): tiny trees with 4 leaves, each one trained on what the team still gets wrong
pred_a, pred_b = np.full_like(ya, ya.mean()), np.full_like(yb, ya.mean())
for i in range(1, 1001):
    t = DecisionTreeRegressor(max_depth=2, random_state=i - 1).fit(Xa, ya - pred_a)    # fit the leftovers
    pred_a += 0.3 * t.predict(Xa); pred_b += 0.3 * t.predict(Xb)
    if i in (1, 10, 100, 1000): print(f"relay of {i:4d}: off by {usd(off(pred_b))}")
