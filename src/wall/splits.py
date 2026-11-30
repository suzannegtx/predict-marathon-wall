"""Edition-level splits (protocol §8): temporal periods, GroupKFold by edition, leave-one-race-out.

The unit of splitting is the edition (D8). `assert_training_only` is the feasibility guard (D21):
any model fitted or scored during the feasibility study must receive training editions only.
"""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from wall.config import load_splits


class SplitGuardError(ValueError):
    """Rows outside the training period reached a feasibility model."""


def edition_id(df: pd.DataFrame) -> pd.Series:
    return df["race"].astype(str) + "|" + df["year"].astype(str)


def assert_training_only(df: pd.DataFrame, splits: dict | None = None) -> None:
    t = (splits or load_splits())["temporal"]
    if (df["year"] > t["train_max_year"]).any():
        n = int((df["year"] > t["train_max_year"]).sum())
        raise SplitGuardError(f"{n} rows after {t['train_max_year']} passed to a feasibility model")


def group_kfold(df: pd.DataFrame, n_splits: int = 5) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """GroupKFold by edition (tuning level 1): no edition is in both train and validation folds."""
    yield from GroupKFold(n_splits=n_splits).split(df, groups=edition_id(df))


def leave_one_race_out(df: pd.DataFrame) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    races = df["race"].to_numpy()
    for r in sorted(set(races)):
        yield r, np.flatnonzero(races != r), np.flatnonzero(races == r)
