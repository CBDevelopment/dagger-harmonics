import numpy as np

from dec2026.main import column_check, split_windows

COLS = ["MAGLAT", "MLT", "dbe_nez", "dbn_nez", "ddbe_dt", "ddbn_dt"]


def _reading(north_col="dbn_nez"):
    """Auroral stations with north +100 nT at dusk and -100 nT after midnight,
    low-latitude stations with north -50 nT everywhere, plus one empty row."""
    rows = []
    for hour in np.arange(0.5, 24):
        north = 100.0 if 15 <= hour < 21 else -100.0 if hour < 6 else 0.0
        for lat, value in [(67.0, north), (45.0, -50.0)]:
            row = dict.fromkeys(COLS, 0.0) | {"MAGLAT": lat, "MLT": hour}
            row[north_col] = value
            rows.append([row[c] for c in COLS])
    rows.append([np.nan] * len(COLS))
    return np.array(rows)


def test_split_windows_breaks_on_gaps_and_sorts():
    assert split_windows([6060, 60, 0, 120, 6000]) == [[0, 60, 120], [6000, 6060]]


def test_column_check_shows_north_pattern_in_dbn():
    out = column_check([_reading(), _reading()], COLS)
    assert out["dbn_nez"]["dusk"] == 100
    assert out["dbn_nez"]["dawn"] == -100
    assert out["dbn_nez"]["low"] == [-50, -50, -50, -50]
    assert out["dbe_nez"]["dusk"] == 0


def test_column_check_follows_the_values_when_columns_are_swapped():
    out = column_check([_reading(north_col="dbe_nez")], COLS)
    assert out["dbe_nez"]["dusk"] == 100
    assert out["dbn_nez"]["dusk"] == 0


def test_column_check_skips_hours_with_an_empty_sector():
    gap = _reading()
    gap[(gap[:, 0] == 45) & (gap[:, 1] < 6)] = np.nan
    out = column_check([gap] * 60 + [_reading()] * 60, COLS)
    assert out["dbn_nez"]["low"] == [-50, -50, -50, -50]
