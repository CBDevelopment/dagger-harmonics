from pathlib import Path
from typing import Literal

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import Dataset, DataLoader


def load_file(filepath: Path) -> pd.DataFrame:
    return pd.DataFrame(np.load(filepath, allow_pickle=True))


def maglat_to_rad(maglat):
    return np.deg2rad(90 - maglat)


def mlt_to_rad(mlt):
    return mlt * (np.pi / 12)


class DAGGERDataset(Dataset):
    def __init__(
        self,
        data_df: pd.DataFrame,
        omni_features: list,
        supermag_features: list,
        scalers: pd.DataFrame,
        nan_fill: Literal["zero", "lerp"],
    ):
        self.df = data_df
        self.omni_features = omni_features
        self.supermag_features = supermag_features
        self.scalers = scalers
        self.nan_fill = nan_fill

    def __len__(self):
        return len(self.df)

    def build_features_omni(self, omni):
        # Unscale f107 and dipole
        mean, std = self.scalers["omni"]

        # TODO: Check with Vishal if f107 is scaled in the data, but continue by unscaling it for now
        f107_index = self.omni_features.index("f107")
        f107 = omni[:, f107_index] * std[f107_index] + mean[f107_index]

        # TODO: Dipole has a constant value of -25.481 unscaled, Vishal: is this actually a useful input?
        dipole_index = self.omni_features.index("dipole")
        t = omni[:, dipole_index] * std[dipole_index] + mean[dipole_index]

        col = {name: omni[:, j] for j, name in enumerate(self.omni_features)}
        by, bz, vx, vy, vz, theta_c = (
            col["by"],
            col["bz"],
            col["vx"],
            col["vy"],
            col["vz"],
            col["clock_angle"],
        )
        BT = np.sqrt(by**2 + bz**2)
        VSW = np.sqrt(vx**2 + vy**2 + vz**2)
        features = {
            "Bx": col["bx"],
            "By": by,
            "Bz": bz,
            "BT": BT,
            # "Vx": vx,
            # "Vy": vy,
            # "Vz": vz,
            "VSW": VSW,
            "t": t,
            "theta_c": theta_c,
            "T": col["temperature"],
            "sqrtf107": np.sqrt(f107),
            "BTcos_theta_c": BT * np.cos(theta_c),
            "VSWcos_theta_c": VSW * np.cos(theta_c),
            "tcos_theta_c": t * np.cos(theta_c),
            "sqrtf107cos_theta_c": np.sqrt(f107) * np.cos(theta_c),
            "BTsin_theta_c": BT * np.sin(theta_c),
            "VSW_sin_theta_c": VSW * np.sin(theta_c),
            "t_sin_theta_c": t * np.sin(theta_c),
            "sqrtf107_sin_theta_c": np.sqrt(f107) * np.sin(theta_c),
            "BT_cos_2theta_c": BT * np.cos(2 * theta_c),
            "VSW_cos_2theta_c": VSW * np.cos(2 * theta_c),
            "BT_sin_2theta_c": BT * np.sin(2 * theta_c),
            "VSW_sin_2theta_c": VSW * np.sin(2 * theta_c),
        }
        return np.stack(list(features.values()), axis=1)

    def fill_omni_gaps(self, omni, fill: Literal["zero", "lerp"]):
        if fill == "zero":
            # Follow Section 2.3 of DAGGER https://arxiV.org/pdf/2205.12734
            return np.nan_to_num(omni)
        elif fill == "lerp":
            # Linear interpolation between values
            out = omni.copy()
            minutes = np.arange(len(out))
            for j in range(out.shape[1]):
                known = ~np.isnan(out[:, j])
                if known.sum() > 0:
                    out[~known, j] = np.interp(
                        minutes[~known], minutes[known], out[known, j]
                    )
            # Recompute Clock Angle
            by, bz, ca = (
                self.omni_features.index(n) for n in ("by", "bz", "clock_angle")
            )
            out[:, ca] = np.arctan2(out[:, by], out[:, bz]) % (2 * np.pi)
            return out
        else:
            raise ValueError("fill argument invalid")

    def __getitem__(self, i):
        row = self.df.iloc[i]
        ### SuperMAG ###
        future_supermag = row["future_supermag"][0]
        # Shape [175]
        colat_rad = maglat_to_rad(
            future_supermag[:, self.supermag_features.index("MAGLAT")]
        )
        # Shape [175]
        mlt_rad = mlt_to_rad(future_supermag[:, self.supermag_features.index("MLT")])
        # Shape [175, 2]
        target = future_supermag[
            :,
            [
                self.supermag_features.index("dbe_nez"),
                self.supermag_features.index("dbn_nez"),
            ],
        ]

        # Shape [175]
        valid_stations = (
            ~np.isnan(colat_rad) & ~np.isnan(mlt_rad) & (~np.isnan(target)).all(axis=1)
        )

        # Follow Section 2.3 of DAGGER https://arxiv.org/pdf/2205.12734
        # Fill empty SuperMAG station readings with 0
        np.nan_to_num(colat_rad, copy=False)
        np.nan_to_num(mlt_rad, copy=False)
        np.nan_to_num(target, copy=False)

        ### OMNI ###
        # Shape [120, 15]
        omni = row["past_omni"]
        # Follow Section 2.3 of DAGGER https://arxiv.org/pdf/2205.12734
        if self.nan_fill == "lerp":
            omni = self.fill_omni_gaps(omni, fill="lerp")
        # Follow Section 2.2 of DAGGER https://arxiv.org/pdf/2205.12734 to create the inputs
        omni = self.build_features_omni(omni)
        # TODO: Standardize
        omni = self.fill_omni_gaps(omni, fill="zero")

        return {
            "omni": torch.as_tensor(omni, dtype=torch.float32),
            "colat_rad": torch.as_tensor(colat_rad, dtype=torch.float32),
            "mlt_rad": torch.as_tensor(mlt_rad, dtype=torch.float32),
            "target": torch.as_tensor(target, dtype=torch.float32),
            "valid_stations": torch.as_tensor(valid_stations),
        }


if __name__ == "__main__":
    # Data are numpy arrays
    DATA = Path("../../data")
    val_data_2010_df = load_file(DATA / "val_data_2010.p")
    scalers_df = load_file(DATA / "scalers.p")
    print(scalers_df["omni"])
    omni_features = list(np.ravel(load_file(DATA / "omni_features.p")))
    print(omni_features)
    supermag_features = list(np.ravel(load_file(DATA / "supermag_features.p")))

    dataset = DAGGERDataset(
        val_data_2010_df[
            ["past_omni", "past_dates", "future_supermag", "future_dates"]
        ],
        omni_features,
        supermag_features,
        scalers_df,
        nan_fill="zero",
    )
    for key, value in dataset[0].items():
        print(key, value.shape, value.dtype, torch.isnan(value).sum())
