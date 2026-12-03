# 
# Vanesska Hall and Jaspreet Sahota
# CS 120
# 
# Solely identify models with similar IID accuracy to create pairs and establishes ground-truth labels.
# Separate 
# ------------------------------------------------------------------------------
from itertools import combinations
import numpy as np
from train_models import RESULTS
# replace threshold as percentile of all pairwise differences 
THRESHOLD = 10

# Finding pairs that have similar IID validation accuracy
def find_pairs(values):
    # all possible combinations /pairs within set threshold
    diffs = [abs(a - b) for a, b in combinations(values, 2)]
    tol = float(np.percentile(diffs, THRESHOLD))
    pairs = [(i, j) for i, j in combinations(range(len(values)), 2)
             if abs(values[i] - values[j]) <= tol]
    return pairs, tol

# ensure there is somewhat of a distributional change betweene either model
PAIRS = {}
for fam, r in RESULTS.items():
    # Guard in case there is no distributional change at all
    assert np.std(r["val_loss"]) > 0, [fam] 
    PAIRS[fam], tol = find_pairs(r["val_loss"])
    print(f"[{fam}] tolerance={tol:.4f}  pairs={len(PAIRS[fam])}")

