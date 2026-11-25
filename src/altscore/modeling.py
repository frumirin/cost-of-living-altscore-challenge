"""
Modeling helpers shared by the notebooks (03 onward).

They keep the validation setup identical across notebooks: the same folds,
the same gradient boosting parameters and the same metric, so every RMSE is
directly comparable with the previous ones.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, RepeatedKFold, cross_val_score

from altscore.config import OUTPUTS

SEED = 42
SCORING = "neg_root_mean_squared_error"


def make_folds():
    """5-fold split used for every comparison between models."""
    return KFold(n_splits=5, shuffle=True, random_state=SEED)


def make_repeated_folds():
    """5-fold split repeated with 5 different shuffles, less tied to one split."""
    return RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED)


def gbm(cols=(), **params):
    """Gradient boosting with the project's fixed parameters.

    The columns "city" and "kcity_<k>" are treated as categorical. Keyword arguments
    replace the fixed parameters (notebook 08 uses them to tune the model).
    """
    categorical = [c for c in cols if c == "city" or c.startswith("kcity_")] or None
    settings = dict(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                    random_state=SEED, categorical_features=categorical)
    settings.update(params)
    return HistGradientBoostingRegressor(**settings)


def cv_rmse(model, X, y, cv, n_jobs=None):
    """RMSE of `model` in each fold of `cv` (lower is better)."""
    return -cross_val_score(model, X, y, cv=cv, scoring=SCORING, n_jobs=n_jobs)


def paired_difference(scores, reference):
    """Compare two models fold by fold, using the same folds for both.

    Returns the mean RMSE difference (negative = better than `reference`), its standard
    error and the share of folds where the model beat the reference. This is a sharper
    comparison than the means alone, because both models see the same hard and easy folds.
    """
    diff = np.asarray(scores) - np.asarray(reference)
    return diff.mean(), diff.std() / np.sqrt(len(diff)), (diff < 0).mean()


def feature_importance(make_model, X, y, cols, folds, top=15):
    """Permutation importance on the first fold's validation set.

    Each column is shuffled and the increase in RMSE shows how much the model
    relies on it. `make_model` is a function that returns a fresh model.
    """
    train_idx, valid_idx = next(folds.split(X))
    model = make_model().fit(X.iloc[train_idx][cols], y.iloc[train_idx])
    imp = permutation_importance(model, X.iloc[valid_idx][cols], y.iloc[valid_idx],
                                 scoring=SCORING, n_repeats=10, random_state=SEED)
    return (pd.DataFrame({"feature": cols, "rmse_increase": imp.importances_mean})
              .sort_values("rmse_increase", ascending=False)
              .head(top))


def save_submission(hex_ids, predictions, filename):
    """Write outputs/<filename> with predictions clipped to the valid range 0-1."""
    path = OUTPUTS / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"hex_id": hex_ids, "cost_of_living": np.clip(predictions, 0, 1)}
                 ).to_csv(path, index=False)
    return path
