import pandas as pd
import pytest

from marathon_predictor.features import PACE_COLS, add_pace_features, add_targets


def make_runner(pace_first_half, pace_second_half):
    """Build one runner with constant pace (s/km) in each half."""
    half = 21.0975
    return {
        "split_5k": 5 * pace_first_half,
        "split_10k": 10 * pace_first_half,
        "split_15k": 15 * pace_first_half,
        "split_20k": 20 * pace_first_half,
        "time_half": half * pace_first_half,
        "time_full": half * pace_first_half + half * pace_second_half,
    }


def test_even_pace_gives_constant_pace_features():
    df = pd.DataFrame([make_runner(300, 300)])
    out = add_pace_features(df)
    assert out[PACE_COLS].to_numpy() == pytest.approx(300)
    assert out["slowdown_15_20_vs_0_5"].to_numpy() == pytest.approx(1.0)


def test_slowdown_gives_slowdown_feature():
    half = 21.0975
    df = pd.DataFrame(
        [
            {
                "split_5k": 5 * 300,
                "split_10k": 10 * 300,
                "split_15k": 15 * 300,
                "split_20k": 15 * 300 + 5 * 360,
                "time_half": (half - 20) * 360 + 15 * 300 + 5 * 360,
                "time_full": (half - 20) * 360 + 15 * 300 + 5 * 360 + half * 360,
            }
        ]
    )
    out = add_pace_features(df)
    assert out["slowdown_15_20_vs_0_5"].to_numpy() == pytest.approx(1.2)


def test_even_pace_gives_hit_wall_label():
    df = pd.DataFrame([make_runner(300, 300)])
    out = add_targets(df)
    assert out["hit_wall"].iloc[0] == 0.0


def test_slowdown_gives_hit_wall_label():
    df = pd.DataFrame([make_runner(300, 400)])
    out = add_targets(df)
    assert out["hit_wall"].iloc[0] == 1.0


def test_missing_half_split_gives_nan_hit_wall_label():
    runner = make_runner(300, 300)
    runner["time_half"] = None
    df = pd.DataFrame([runner])
    out = add_targets(df)
    assert pd.isna(out["hit_wall"].iloc[0])
