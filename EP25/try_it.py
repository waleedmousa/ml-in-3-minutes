"""ML in 3 Minutes EP25 - ROC and AUC. A simulated airport scanner: 1,000 bags, 50 carry a threat."""
# pip install numpy
import numpy as np

rng = np.random.default_rng(25)
n, threats = 1000, 50
y = np.zeros(n, int); y[rng.choice(n, threats, replace=False)] = 1          # 1 = this bag carries a threat
# the scanner never says yes or no: it gives every bag a score between 0 and 1 (threat bags score higher on average)
score = np.clip(np.where(y == 1, rng.normal(.66, .17, n), rng.normal(.33, .16, n)), .01, .99)

print("dial   threats caught   false alarms   alarms that are real")
for dial in (0.8, 0.5, 0.2):                                                 # alarm only if the score is at least this high
    alarm = score >= dial
    caught, false = int((alarm & (y == 1)).sum()), int((alarm & (y == 0)).sum())
    print(f"{dial:.1f}    {caught:2d} of {threats}         {false:3d} of {n - threats}     {100 * caught / (caught + false):.0f}%")

# the ROC curve: sweep the dial from strict to jumpy and plot caught vs bothered; AUC is the area under it
order = np.argsort(-score)
tpr = np.r_[0, np.cumsum(y[order]) / threats]                                # share of threats caught
fpr = np.r_[0, np.cumsum(1 - y[order]) / (n - threats)]                      # share of innocent bags bothered
print(f"AUC (area under the ROC curve): {np.trapezoid(tpr, fpr):.3f}")

# what that number means: take every (threat bag, safe bag) pair and ask who got the higher score
P, N = score[y == 1], score[y == 0]
print(f"threat scored higher than the safe bag in {100 * (P[:, None] > N[None]).mean():.1f}% of all {len(P) * len(N):,} pairs")
