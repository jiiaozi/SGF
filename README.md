# SGF: scale-matched group faithfulness

Reference implementation for the paper *Per-wavelength deletion misreads near-infrared
spectra: scale-matched group faithfulness for crop-quality calibration*.

A deletion-based faithfulness test asks whether an attribution is telling the truth: rank
the wavelengths, delete the important ones, check that the prediction falls. On a
near-infrared spectrum that test misreports, for two reasons that turn out to hide each
other.

- The instrument samples every 3 nm while an absorption band is tens of nanometres wide, so
  deleting one wavelength leaves an intact copy at its neighbour and the band reads as
  unimportant even when the model relies on it.
- Replacing a wavelength with a constant produces a shape no instrument could record, and
  the model answers the artefact rather than the missing information.

SGF corrects one each. It reads the group width from the autocorrelation of the spectra,
deletes whole groups so a redundant neighbour cannot absorb the deletion, and refills every
deleted group by continuum interpolation so the perturbed spectrum stays on the manifold.

## Files

| File | What it is |
|---|---|
| `sgf.py` | The whole method. Group width from autocorrelation, contiguous grouping, the continuum deletion operator, and the two diagnostics (superadditivity and leakage). Only numpy. The model is passed in as a callable, so it works with any regressor. |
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
PLS RMSEP on the held-out season: 1.025 dry-matter percent

autocorrelation length 24 nm against a 3 nm sampling grid, so the input is oversampled about 8 times
that gives 12 groups of about 9 wavelengths each

C-H core 900-925 nm, 9 wavelengths
  superadditivity  8.13   (empirical null on scattered groups: 0.54, so 15x)
  leakage          40x  (the whole group against its strongest single wavelength)

on-manifold group deletion, dry-matter percent
  C-H core   1.085
  water      0.583
  ratio      1.9   (carbohydrate over the water proxy)
```

The paper reports the same quantities for a convolutional network, where superadditivity is
8.22 and the carbohydrate to water ratio is 8.7. That the linear model gives 8.13 on the same
band is the point of running it here: the inflation belongs to the measurement geometry, not
to anything a network learned. Computed on the raw input perturbation with no model fitted at
all, it is still 7.12.

## Using it on your own data

```python
from sgf import correlation_length, build_groups, superadditivity, group_effect

lag, width_nm, _ = correlation_length(X_train, wavelengths)
groups = build_groups(wavelengths, width_nm)

predict = lambda X: model.predict(X).ravel()
print(superadditivity(predict, X_eval, group_indices))
print(group_effect(predict, X_eval, group_indices))
```

The cheap check before trusting any per-feature deletion result on spectra: compute the
autocorrelation length of the preprocessed input and compare it against the sampling
interval. If the ratio is far from one the input is oversampled, per-feature deletion will
understate every coherent band, and the grouping scale is already known from that same
calculation.

One caveat carried over from the paper. The continuum operator falls back to a constant
wherever a deleted run reaches an end of the range and has no outer anchor on that side, so
exclude any group that touches an end from analyses that range over groups. In the paper
that is the group at the lower edge only, because the windows analysed there stop short of
the upper end.

A second one, worth checking before trusting any autocorrelation length. `correlation_length`
caps the lag it searches. On a second derivative the correlation drops through the threshold
well inside the default cap, but on raw absorbance it does not, and a capped search returns
the cap rather than the answer. The function now warns when that happens.

## Scope

This repository is the method and a self-contained example, not the full experimental suite.
The complete scripts behind every figure and table in the paper, including the convolutional
network, the cross-season ablations, the group-width sweep, and the operator control, are
available from the corresponding author.

## Citation

Zhao, H. and Mohd Noor, M. H. Per-wavelength deletion misreads near-infrared spectra:
scale-matched group faithfulness for crop-quality calibration. Under review.

## License

MIT, see `LICENSE`.
