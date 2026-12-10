# Human data of Wu et al. (2018)

The data, environments and published model fits of Experiment 2 (the 11 x 11 grid) of

> Wu, C. M., Schulz, E., Speekenbrink, M., Nelson, J. D., & Meder, B. (2018). Generalization
> guides human exploration in vast decision spaces. *Nature Human Behaviour*, 2, 915–924.
> https://doi.org/10.1038/s41562-018-0467-4

Cite that paper when you use these files.

## Source

The authors' repository, https://github.com/charleywu/gridsearch, at commit `0010120`
(2020-02-15). The files are copied without change to their content (line endings of
`experimentData2D.csv` normalised). Column meanings and the authors' conventions (how their
`x` and `y` map to a tile, how rewards are scaled) are described in the docstring of
`pipeline/human.py`.

| File | Source in the authors' repository | Contents |
|---|---|---|
| `experimentData2D.csv` | `analysis2D/ExperimentData/experimentData2D.csv` | 80 participants, one row each: goal (`scenario`), environment class (`kernel`), order of the round lengths (`horizon`), the scale and environment of each of the 8 rounds, and every click with its reward (`searchHistory`). The row number (1–80) is the participant id |
| `environments/kernel1_rough.json` | `experiment2D/kernel1.json` | 20 rough environments (length scale 1), 121 tiles each, values in [0, 1] |
| `environments/kernel2_smooth.json` | `experiment2D/kernel2.json` | 20 smooth environments (length scale 2) |
| `published_fits/paramEstimates.csv` | `analysis2D/modelResults/`, `analysis2D/rationalModels/parameters/` | Cross-validated fits of 27 models: one row per model, participant and held-out round, with the held-out negative log-likelihood and the parameter estimates |

The pipeline reads these files through `pipeline/human.py`: the recorded rounds and boards of
the participants (the matched rounds and the boards of "One or 21 clicks left"), the
environments, and the published fits (the human-model reference agent, which simulates the
model fitted to each participant). The test suite checks that this repository's likelihood of
the published models equals the authors' values (`tests/test_cogmodels.py`). Other files of
the authors' `published_fits` (per-model parameter files, per-participant summaries) repeat
`paramEstimates.csv` and are not included.

Every new run folder records a hash of the files of this folder except this README
(`run.data_hash`).

## Licence

MIT, Copyright (c) 2017 Charley M. Wu & Eric Schulz; see `LICENSE` in this folder. The files are
redistributed here under that licence.

Run folders in `runs/` (listed in `runs/MANIFEST.md`) contain this material: the folders that
play the participants' recorded rounds, or ask about boards from them, hold the study's
landscapes and the participants' clicks. That material stays under this licence and notice.
