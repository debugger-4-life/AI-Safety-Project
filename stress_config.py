# sets up all stress tests
# create different levels of severity that each stress test can be evaluated @
# + needed observable & held-out data for each test
# create threshold to define underspecification for each pair 

import numpy as np
from preprocess_data import X_train

SEED = 42   
SUBGROUP_COL = "radius1"
SUBGROUP_CUT = X_train[SUBGROUP_COL].median()

STRESS_SEVERITIES = {
    "gaussian_noise":     [0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
    "feature_masking":    [0.1, 0.2, 0.3, 0.5],
    "distribution_shift": [0.25, 0.5, 1.0, 1.5],
    "subgroup":           [0.0],
}
OBSERVABLE = {"gaussian_noise": 1.0, "feature_masking": 0.3}  
HELD_OUT = ["distribution_shift", "subgroup"]
LABEL_THRESHOLD = 0.05

assert set(OBSERVABLE).isdisjoint(HELD_OUT), "A test cannot be observable and held-out"
assert set(OBSERVABLE) | set(HELD_OUT) == set(STRESS_SEVERITIES), "Every test needs a role"
for _test, _sev in OBSERVABLE.items():
    assert _sev in STRESS_SEVERITIES[_test], f"{_test}: severity {_sev} not defined"