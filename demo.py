"""
Minimal reproduction on the public mango dry-matter data, using PLS only.

No GPU, no pretrained weights, no deep learning framework. It runs in a few
seconds and reproduces the paper's linear-model numbers, which is the point:
the effect this paper reports is a property of the measurement, not of a network.

    python demo.py --csv path/to/MangoDMC_NIR_Data_v3.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression

from sgf import build_groups, correlation_length, group_effect, superadditivity, leakage

CH_CORE = (900, 925)   # carbohydrate C-H third overtone, the certified core
WATER = (958, 985)     # water O-H second overtone, the proxy a drifting calibration leans on


def load(csv):
    """Load the distributed splits as they ship. Calibration and Val Ext only."""
    df = pd.read_csv(csv)
    cols = [c for c in df.columns if str(c).replace(".", "", 1).isdigit()]
    wl = np.array([float(c) for c in cols])
    take = lambda tag: (df[df["Set"] == tag][cols].values.astype(float),
                        df[df["Set"] == tag]["DM"].values.astype(float))
    return take("Cal"), take("Val Ext"), wl


def preprocess(Xtr, Xte, wl):
    """Savitzky-Golay second derivative, crop to 684-990 nm, per-wavelength scaling.

    Scaling statistics come from the training split only.
    """
    Xtr, Xte = (savgol_filter(X, 13, 2, deriv=2, axis=1) for X in (Xtr, Xte))
    keep = (wl >= 684) & (wl <= 990)
    Xtr, Xte, wl = Xtr[:, keep], Xte[:, keep], wl[keep]
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-8
    return (Xtr - mu) / sd, (Xte - mu) / sd, wl


def window(wl, lo, hi):
    return np.flatnonzero((wl >= lo) & (wl <= hi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="MangoDMC_NIR_Data_v3.csv")
    ap.add_argument("--ndraw", type=int, default=30, help="scattered groups for the empirical null")
    args = ap.parse_args()

    (Xtr, ytr), (Xte, yte), wl = load(args.csv)
    Xtr, Xte, wl = preprocess(Xtr, Xte, wl)
    print(f"calibration {Xtr.shape}, external season {Xte.shape}, {len(wl)} wavelengths")

    pls = PLSRegression(n_components=13, scale=False).fit(Xtr, ytr)
    predict = lambda X: pls.predict(X).ravel()
    rmse = float(np.sqrt(((predict(Xte) - yte) ** 2).mean()))
    print(f"PLS RMSEP on the held-out season: {rmse:.3f} dry-matter percent\n")

    # Step 1: the group width is read from the data, not chosen by hand.
    lag, width_nm, _ = correlation_length(Xtr, wl)
    grid = float(np.median(np.diff(wl)))
    print(f"autocorrelation length {width_nm:.0f} nm against a {grid:.0f} nm sampling grid, "
          f"so the input is oversampled about {width_nm / grid:.0f} times")
    groups = build_groups(wl, width_nm)
    print(f"that gives {len(groups)} groups of about {int(np.median([len(g) for g in groups]))} "
          f"wavelengths each\n")

    # Step 2: how badly per-wavelength deletion understates a coherent band.
    core = window(wl, *CH_CORE)
    water = window(wl, *WATER)
    sa = superadditivity(predict, Xte, core)
    lk = leakage(predict, Xte, core)

    rng = np.random.default_rng(0)
    null = [superadditivity(predict, Xte, rng.choice(len(wl), len(core), replace=False))
            for _ in range(args.ndraw)]
    null = float(np.mean(null))

    print(f"C-H core {CH_CORE[0]}-{CH_CORE[1]} nm, {len(core)} wavelengths")
    print(f"  superadditivity  {sa:.2f}   (empirical null on scattered groups: {null:.2f}, "
          f"so {sa / null:.0f}x)")
    print(f"  leakage          {lk:.0f}x  (the whole group against its strongest single wavelength)\n")

    # Step 3: what the corrected reading says the model relies on.
    e_core = group_effect(predict, Xte, core)
    e_water = group_effect(predict, Xte, water)
    print(f"on-manifold group deletion, dry-matter percent")
    print(f"  C-H core   {e_core:.3f}")
    print(f"  water      {e_water:.3f}")
    print(f"  ratio      {e_core / e_water:.1f}   (carbohydrate over the water proxy)")


if __name__ == "__main__":
    main()
