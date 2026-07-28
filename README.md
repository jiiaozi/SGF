# SGF: scale-matched group faithfulness

Reference implementation for the paper *SGF: scale-matched group faithfulness for
deletion-based testing of near-infrared calibration models*.

A deletion-based faithfulness test asks whether an attribution is telling the truth: rank
the wavelengths, delete the important ones, check that the prediction falls. On a
near-infrared spectrum that test carries two errors, and they point in opposite directions.

- The instrument samples every 3 nm while an absorption band is tens of nanometres wide, so
  deleting one wavelength leaves an intact copy at its neighbour, and the band reads as
  unimportant even when the model relies on it.
- Replacing a wavelength with a constant pushes the other way. The result is a shape no
  instrument could record, the model answers the artefact, and every single-wavelength
  deletion is inflated.

Both errors enter the same ratio and cancel, so the statistic a practitioner reports comes
out near the value independent wavelengths would give and the test appears sound. SGF
corrects one each. It reads the group width from the autocorrelation of the spectra, deletes
whole groups so a redundant neighbour cannot absorb the deletion, and refills every deleted
group by continuum interpolation so the perturbed spectrum stays on the manifold.

## Files

| File | What it is |
|---|---|
| `sgf.py` | The whole method. Group width from autocorrelation, contiguous grouping, the continuum deletion operator, the two diagnostics (superadditivity and leakage), the displacement normalisation, and the empirical null. Only numpy. The model is passed in as a callable, so it works with any regressor. |
| `demo.py` | Minimal reproduction on the public mango data with PLS. No GPU, no pretrained weights, no deep learning framework, runs in a few seconds. |

## Data

The mango dry-matter dataset is public and is not redistributed here. Download it from
Mendeley Data, [10.17632/46htwnp833.5](https://doi.org/10.17632/46htwnp833.5), and use
`MangoDMC_NIR_Data_v3.csv`. The splits are used exactly as distributed, with no resampling.

## Run it

```bash
pip install -r requirements.txt
python demo.py --csv path/to/MangoDMC_NIR_Data_v3.csv
```

Expected output, which reproduces the linear-model numbers in the paper:

```
calibration (7413, 103), external season (1448, 103), 103 wavelengths
PLS RMSEP on the held-out season: 1.025 dry-matter percent

autocorrelation length 24 nm against a 3 nm sampling grid, so the input is oversampled about 8 times
that gives 12 groups of about 9 wavelengths each

C-H core 900-925 nm, 9 wavelengths
  superadditivity  8.13   (empirical null on scattered groups: 0.511 +/- 0.118, so 16x)
  leakage          40x  (the whole group against its strongest single wavelength)

on-manifold group deletion, dry-matter percent
  C-H core   raw 1.085   displacement 2.439   normalised 0.445
  water      raw 0.583   displacement 1.672   normalised 0.349
  ratio      raw 1.86      normalised 1.28   (carbohydrate over the water proxy)

deleting the C-H core displaces the input 1.46 times as far as
deleting water, which is the part of the raw ratio that is not reliance.
```

The paper reports the same quantities for a convolutional network, where superadditivity is
8.22 against the same null. That the linear model gives 8.13 on the same band is the point of
running it here: the inflation belongs to the measurement geometry, not to anything a network
learned. Computed on the raw input perturbation with no model fitted at all, it is still 7.12.

## Three things worth knowing before you use it

**The null is measured, not assumed.** Superadditivity does not equal one for independent
wavelengths, because the per-sample absolute values in the denominator are summed over signed
contributions that partly cancel in the numerator. Compare against `scattered_null` instead,
which draws width-matched groups under the same fill operator. That function keeps the drawn
members at least `min_gap` wavelengths apart, and the gap matters: a uniform draw can return
neighbours, and a scattered group that is itself collinear inflates the null and hides the
effect you are trying to measure.

**Compare groups on the normalised effect, not the raw one.** Deleting a group in a steep part
of the spectrum displaces the input further than deleting one of the same width in a flat part.
`normalised_effect` divides by that displacement, which is computed from the inputs alone with
no model involved. On the mango windows the displacement differs by a factor of 1.46, so the
raw ratio credits the carbohydrate window for something that is not reliance.

**Exclude groups that touch an end of the range.** The continuum operator falls back to a
constant wherever a deleted run has no outer anchor on one side. In the paper that is the group
at the lower edge only, because the windows analysed there stop short of the upper end.

## Using it on your own data

```python
from sgf import (correlation_length, build_groups, superadditivity,
                 scattered_null, normalised_effect)

lag, width_nm, _ = correlation_length(X_train, wavelengths)   # threshold 0.25 by default
groups = build_groups(wavelengths, width_nm)

predict = lambda X: model.predict(X).ravel()
null, null_sd = scattered_null(predict, X_eval, width=len(groups[0]))
print(superadditivity(predict, X_eval, group_indices) / null)   # enrichment over the null
print(normalised_effect(predict, X_eval, group_indices))        # comparable across positions
```

The cheap check before trusting any per-feature deletion result on spectra: compute the
autocorrelation length of the preprocessed input and divide it by the sampling interval. If
the ratio is far from one the input is oversampled, per-feature deletion will understate every
coherent band, and the grouping scale is already known from that same calculation.

The threshold in `correlation_length` is the one free choice in the method, so it is worth
stating. On these spectra a threshold of 1/e returns 21 nm and the default of 0.25 returns
24 nm; the paper uses 24 nm and repeats its diagnosis from 15 to 36 nm, where the conclusion
does not change. The function also caps the lag it searches, and warns when the correlation is
still above the threshold at the cap, because on raw absorbance it does not drop through inside
any reasonable cap.

## Scope

This repository is the method and a self-contained example, not the full experimental suite.
The complete scripts behind every figure and table in the paper, including the convolutional
network, the cross-season ablations, the group-width sweep, and the operator control, are
available from the corresponding author.

## Citation

Zhao, H. and Mohd Noor, M. H. SGF: scale-matched group faithfulness for deletion-based
testing of near-infrared calibration models. Under review.

## License

MIT, see `LICENSE`.
