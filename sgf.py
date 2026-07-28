"""
SGF: scale-matched group faithfulness for near-infrared spectra.

A deletion-based faithfulness test carries two errors on a spectrum, and they
point in opposite directions. Neighbouring wavelengths are near-duplicate
measurements, so deleting one leaves an intact copy next to it and the band reads
as unimportant. Replacing a wavelength with a constant pushes the other way,
producing a shape no instrument could record, which inflates every single-wavelength
deletion. The two meet in the same ratio and cancel, so the reported statistic
looks ordinary. SGF corrects one each: it reads the group width from the
autocorrelation of the spectra, deletes whole groups, and refills every deleted
group by continuum interpolation.

Only numpy is required. The model is passed in as a callable, so this works with
any regressor.
"""
import warnings

import numpy as np

__all__ = [
    "correlation_length",
    "build_groups",
    "delete_continuum",
    "group_effect",
    "single_effects",
    "superadditivity",
    "leakage",
    "input_displacement",
    "normalised_effect",
    "scattered_null",
]


def correlation_length(X, wl, thresh=0.25, maxlag=40):
    """Lag at which the spectra decorrelate, in nanometres.

    This is the effective resolution of the measurement, and SGF uses it as the
    group width. Compare it against the sampling interval: if the ratio is far
    from one the input is oversampled and per-wavelength deletion will understate
    every coherent band.

    The threshold is the one free choice here, so state it. On the mango
    second-derivative spectra a threshold of 1/e returns 21 nm and the default of
    0.25 returns 24 nm, against a 3 nm grid; the paper uses 24 nm throughout and
    repeats its diagnosis from 15 to 36 nm, where the conclusion does not change.

    Note the maxlag cap. If the correlation never falls below the threshold
    inside it, the function warns and returns the cap, which is a lower bound
    and not the decorrelation point. Raw absorbance needs a far larger cap than
    a second derivative does; on this data it stays above the threshold well
    past 300 nm, so the default cap would silently report 120 nm instead.
    """
    Xz = (X - X.mean(0)) / (X.std(0) + 1e-12)
    n = Xz.shape[1]
    corr = []
    for lag in range(1, min(maxlag, n - 1) + 1):
        corr.append(float((Xz[:, :-lag] * Xz[:, lag:]).mean()))
    corr = np.asarray(corr)
    below = np.flatnonzero(corr < thresh)
    if len(below):
        lag = int(below[0] + 1)
    else:
        lag = len(corr)
        warnings.warn(
            f"correlation is still above {thresh} at the maxlag cap of {maxlag}; "
            f"the returned length is a lower bound, not the decorrelation point. "
            f"Raise maxlag.", RuntimeWarning, stacklevel=2)
    grid = float(np.median(np.diff(np.asarray(wl, float))))
    return lag, lag * grid, corr


def build_groups(wl, width_nm):
    """Cut the wavelength axis into contiguous groups spanning width_nm each."""
    wl = np.asarray(wl, float)
    groups, cur, start = [], [], wl[0]
    for i, w in enumerate(wl):
        if w - start > width_nm and cur:
            groups.append(np.array(cur))
            cur = []
            start = w
        cur.append(i)
    if cur:
        groups.append(np.array(cur))
    return groups


def delete_continuum(X, mask):
    """Delete the masked wavelengths by continuum interpolation.

    Each contiguous run of deleted wavelengths is replaced by a straight line
    between the surviving values on either side, so the perturbed spectrum keeps
    the smooth shape of a real one instead of collapsing to a flat constant.

    The operator falls back to a constant wherever a deleted run reaches an end
    of the range and has no outer anchor on that side. Exclude any group that
    touches an end from analyses that range over groups. In the paper that is
    the group at the lower edge only, because the windows analysed there stop
    short of the upper end and keep an anchor on both sides.
    """
    Xp = X.copy()
    P = X.shape[1]
    j = 0
    while j < P:
        if not mask[j]:
            j += 1
            continue
        k = j
        while k < P and mask[k]:
            k += 1
        lo, hi, left, right = j, k - 1, j - 1, k
        if left < 0 and right >= P:
            pass
        elif left < 0:
            Xp[:, lo:hi + 1] = X[:, right][:, None]
        elif right >= P:
            Xp[:, lo:hi + 1] = X[:, left][:, None]
        else:
            xa, xb = X[:, left], X[:, right]
            t = np.linspace(0, 1, hi - lo + 3)[1:-1]
            Xp[:, lo:hi + 1] = xa[:, None] * (1 - t)[None, :] + xb[:, None] * t[None, :]
        j = k
    return Xp


def _mask(P, idx):
    m = np.zeros(P, bool)
    m[np.asarray(idx, int)] = True
    return m


def group_effect(predict, X, idx):
    """E(G): mean absolute change in prediction when the whole group is removed.

    The absolute value is taken per sample and then averaged, so samples moving
    in opposite directions do not cancel. Carries the units of the target.
    """
    Xp = delete_continuum(X, _mask(X.shape[1], idx))
    return float(np.abs(predict(X) - predict(Xp)).mean())


def single_effects(predict, X, idx):
    """E({i}) for every wavelength in the group, under the same operator."""
    f0 = predict(X)
    out = []
    for i in np.asarray(idx, int):
        Xp = delete_continuum(X, _mask(X.shape[1], [i]))
        out.append(float(np.abs(f0 - predict(Xp)).mean()))
    return np.asarray(out)


def superadditivity(predict, X, idx):
    """E(G) over the sum of the single-wavelength effects.

    The primary diagnostic. A redundant group loses far more when deleted as a
    unit than the sum of its parts suggests. Independent wavelengths do not give
    exactly one here, because signed contributions partly cancel in the numerator,
    so compare against an empirical null measured on a width-matched scattered
    group rather than against unity.
    """
    return group_effect(predict, X, idx) / float(single_effects(predict, X, idx).sum())


def leakage(predict, X, idx):
    """E(G) over the strongest single-wavelength effect inside the group.

    Quote it as the mean of the per-seed ratios when several models are involved.
    The ratio of the means is a different quantity and comes out slightly lower.
    """
    return group_effect(predict, X, idx) / float(single_effects(predict, X, idx).max())


def input_displacement(X, idx):
    """How far deleting this group moves the input, with no model involved.

    Summed over the group per sample, then averaged over samples. Deleting a
    group in a steep part of the spectrum displaces the input further than
    deleting one of the same width in a flat part, so two groups of equal width
    are not automatically comparable.
    """
    Xp = delete_continuum(X, _mask(X.shape[1], idx))
    return float(np.abs((X - Xp)[:, np.asarray(idx, int)]).sum(1).mean())


def normalised_effect(predict, X, idx):
    """E(G) divided by the displacement its own deletion produces.

    Use this, not the raw effect, whenever groups at different positions are
    compared. The raw effect confounds how much the model relies on a region
    with how far removing that region moves the input; dividing by the
    displacement removes the second part. On the mango data the two chemically
    defined windows differ by a factor of 1.46 on displacement alone, which is
    why the ordering survives normalisation and part of the raw magnitude does not.
    """
    return group_effect(predict, X, idx) / input_displacement(X, idx)


def scattered_null(predict, X, width, n_draw=30, min_gap=3, seed=0):
    """Empirical null for superadditivity: same width, members not collinear.

    Superadditivity does not equal one for independent wavelengths, because the
    per-sample absolute values in the denominator are summed over signed
    contributions that partly cancel in the numerator. So the reference has to be
    measured rather than assumed, on groups of the same width under the same fill.

    min_gap keeps the drawn members at least that many wavelengths apart. Without
    it a uniform draw can return neighbours, and a "scattered" group that is
    itself collinear inflates the null and hides the effect you are measuring.
    """
    rng = np.random.default_rng(seed)
    P = X.shape[1]
    vals = []
    while len(vals) < n_draw:
        g = np.sort(rng.choice(P, width, replace=False))
        if width > 1 and np.min(np.diff(g)) < min_gap:
            continue
        vals.append(superadditivity(predict, X, g))
    return float(np.mean(vals)), float(np.std(vals, ddof=1))
