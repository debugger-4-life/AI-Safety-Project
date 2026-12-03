# 
# Vanesska Hall and Jaspreet Sahota
# CS 120
# 
# This file generates distribution shifts and evaluates models.
#
# --------------------------------------------------------------

import numpy as np
import pandas as pd

from preprocess_data import X_test, y_test, scaler, COLUMNS
from stress_config import SEED, SUBGROUP_COL, SUBGROUP_CUT


def gaussian_noise(X, severity):
    rng = np.random.default_rng(SEED)
    noise = rng.normal(
        loc=0,
        scale=severity * scaler.scale_,
        size=X.shape
    )
    return X + noise

def feature_masking(X, fraction):
    rng = np.random.default_rng(SEED)
    mask = rng.random(X.shape) < fraction
    means = pd.DataFrame(np.tile(scaler.mean_, (len(X), 1)),
                         columns=X.columns, index=X.index)
    return X.mask(mask, other=means)


def distribution_shift(X, severity):
    rng = np.random.default_rng(SEED)
    chosen = rng.choice(len(COLUMNS), size=len(COLUMNS) // 2, replace=False)
    shift = np.zeros(len(COLUMNS))
    shift[chosen] = severity * scaler.scale_[chosen]
    return X + shift


def perturb(test, severity):
    if test == "gaussian_noise":
        return gaussian_noise(X_test, severity)
    if test == "feature_masking":
        return feature_masking(X_test, severity)
    if test == "distribution_shift":
        return distribution_shift(X_test, severity)
    if test == "subgroup":
        return X_test   # no perturbation; the subgroup split is the stress
    raise ValueError(f"Unknown stress test: {test}")


# Organizes by stress strest and severity
def stress_accuracy(models, scaled, test, severity):
    X = perturb(test, severity)
    X_in = scaler.transform(X) if scaled else X     # models were trained on these forms
    y = y_test.to_numpy()
    high = (X_test[SUBGROUP_COL] > SUBGROUP_CUT).to_numpy()

    accs = []
    for m in models:
        correct = m.predict(X_in) == y
        if test == "subgroup":
            accs.append(min(correct[high].mean(), correct[~high].mean()))
        else:
            accs.append(correct.mean())
    return np.array(accs)