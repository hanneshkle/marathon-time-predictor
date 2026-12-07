"""Feature engineering for finish-time prediction at the half-marathon mark."""

import numpy as np
import pandas as pd

from marathon_predictor.baseline import riegel_predict
from marathon_predictor.config import SPLITS_KM

# Checkpoints available at prediction time (up to and including the half)
FIRST_HALF_COLS = ["split_5k", "split_10k", "split_15k", "split_20k", "time_half"]
PACE_COLS = ["pace_0_5", "pace_5_10", "pace_10_15", "pace_15_20", "pace_20_half"]


def add_pace_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add pace (seconds per km) for each first-half segment, a slowdown ratio
    and the Riegel prediction from the half split."""
    df = df.copy()

    # 1) Segment times in seconds
    segment_times = df[FIRST_HALF_COLS].diff(axis=1)
    segment_times["split_5k"] = df["split_5k"]  # first segment is just the split time

    # 2) Segment lengths in km
    distances = [SPLITS_KM[col] for col in FIRST_HALF_COLS]
    segment_km = np.diff(distances, prepend=0)  # first segment is just the split distance

    # 3) Pace per segment = time / length, as new columns pace_0_5, pace_5_10, ...
    df[PACE_COLS] = segment_times / segment_km

    # 4) Slowdown: pace 15-20 km relative to pace 0-5 km
    df["slowdown_15_20_vs_0_5"] = df["pace_15_20"] / df["pace_0_5"]

    # 5) Riegel prediction from the half split
    df["riegel_from_half"] = riegel_predict(
        df["time_half"],
        SPLITS_KM["time_half"],
    )

    return df


def add_targets(df: pd.DataFrame, wall_threshold: float = 1.2) -> pd.DataFrame:
    """Add split_ratio (second half / first half) and the hit_wall label.
    hit_wall is NaN for runners with a missing half split.
    """
    df = df.copy()
    df["split_ratio"] = (df["time_full"] - df["time_half"]) / df["time_half"]
    is_wall = df["split_ratio"] >= wall_threshold
    df["hit_wall"] = is_wall.astype(float).where(df["split_ratio"].notna())
    return df
