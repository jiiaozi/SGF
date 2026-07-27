"""
SGF: scale-matched group faithfulness for near-infrared spectra.

A deletion-based faithfulness test misreports on a spectrum for two reasons.
Neighbouring wavelengths are near-duplicate measurements, so deleting one leaves
an intact copy next to it, and replacing a wavelength with a constant produces a
shape no instrument could record. SGF fixes one each: it reads the group width
from the autocorrelation of the spectra, deletes whole groups, and refills every
deleted group by continuum interpolation.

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
]


def correlation_length(X, wl, thresh=0.25, maxlag=40):
    """Lag at which the spectra decorrelate, in nanometres.

    This is the effective resolution of the measurement, and SGF uses it as the
    group width. Compare it against the sampling interval: if the ratio is far
    from one the input is oversampled and per-wavelength deletion will understate
    every coherent band. On the mango second-derivative spectra this returns
    about 24 nm against a 3 nm grid.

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
    """E(G) over the strongest single-wavelength effect inside the group."""
    return group_effect(predict, X, idx) / float(single_effects(predict, X, idx).max())
