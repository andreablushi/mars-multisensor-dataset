# Multi-Sensor Dataset Pipeline for Mars Tiles

A pipeline that splits Mars into equal-area tiles, gathers the observations of each one from NASA's [Orbital Data Explorer (ODE)](https://ode.rsl.wustl.edu/mars/), and builds them into a training and an evaluation dataset.

## Setup

```bash
uv sync                                     # environment
uv run ruff check . && uv run ruff format . # lint, over the whole repo
```

CTX is calibrated and projected by [USGS ISIS](https://github.com/DOI-USGS/ISIS3), which a local build needs beside the environment, with `ISISROOT` and `ISISDATA` set. `src/mars_multisensor_dataset/building/preprocessing/ctx/isis.py` holds the version and the data it downloads, and installs it when a DigitalHub job starts.

## Running it

Run the three scripts in this order, each here by default or on DigitalHub with `dh=true`:

```bash
uv run python scripts/analysis_pipeline.py   # coverage, ancillary, selection, stats and labels
uv run python scripts/build_training.py      # the training dataset
uv run python scripts/build_evaluation.py    # the evaluation dataset
```

Both builds read what the analysis wrote, so the analysis has to have run first.

## What a build holds

One HDF5 file per tile, `<band>/<column>.h5`, next to the index (`tiles.parquet`, `observations.parquet`) and the manifest (`dataset.json`). The file's attributes hold the tile's name, box, centre longitude and latitude, and the radii of Mars. Each image is one group, `<instrument>/<identifier>`:

| Array | Holds |
|---|---|
| `values` | the measurement, in the axes the group's `axes` attribute names |
| `measured` | whether each ground pixel is measured, in every band |
| `east_m`, `north_m` | metres from the tile centre to each ground pixel, along the geodesic |
| `clutter` | SHARAD only, the simulated cluttergram on the values' grid |
| `label` | the merged PDS labels, as JSON |

CTX at 6 m is stored as 256 px WebP blocks (`blocks`, `block_offsets`) instead of `values`. Its `east_m` and `north_m` hold one position per 8 x 8 pixels, and `covered` says whether any of those pixels is measured.

SHARAD is stored with all its delay rows, and its `first_row_below_atmosphere` attribute says where the atmosphere ends. `building/models/observation.py` reads one back. To return from metres to degrees, walk the geodesic from the centre: `SPHEROID.fwd(centre_lon, centre_lat, degrees(arctan2(east_m, north_m)), hypot(east_m, north_m))`.

## Dataset versions

`configs/version.yaml` names the dataset version every run reads and writes, `halfplanet` by default and `seasonal` for the older build. The selection, stats, labels, verdicts and both builds of a version live under `data/<version>/`, and on DigitalHub under `artifacts/<version>/` as `<version>-selection`, `<version>-dataset-training` and so on. Coverage, metadata and the download caches do not depend on the selection, so every version shares them under `data/analysis/` and `data/building/`.

Every argument is a Hydra `key=value` override, each script's own keys in `configs/scripts/<script>.yaml`; a build also takes the keys of its build config (`share=0.1`), every script the platform's under `digitalhub.` (`digitalhub.resources.build_training.cpu=16`), and `-m` sweeps a comma-separated list.

| Key | Script | What it does |
| --- | --- | --- |
| `only_stats=true` | `analysis_pipeline.py` | skip the download and the measurement, and select, label and read the stats from what is already on disk |
| `force=true` | all | redo finished work rather than skip it |
| `dh=true` | all | submit to DigitalHub instead of running here |
| `ref=<ref>` | all | with `dh=true`, the branch, tag, or commit the platform clones |

## Running it on DigitalHub

[DigitalHub](https://scc-digitalhub.github.io/docs/0.15/) clones a pushed commit, so every change has to be on the branch you name with `ref=` before it can run.

```bash
uv sync --group digitalhub
dhcli register <your-digitalhub-core-endpoint>
dhcli login                                    # opens a browser tab

uv run --group digitalhub python scripts/analysis_pipeline.py dh=true
uv run --group digitalhub python scripts/build_training.py dh=true
uv run --group digitalhub python scripts/build_evaluation.py dh=true
```

A job installs `requirements.txt` when it starts. Export it again whenever `uv.lock` changes, then commit and push it:

```bash
uv export --no-hashes --no-dev --group digitalhub --no-emit-project -o requirements.txt
```

## Downloading what it published

```bash
chmod +x scripts/dh_download.sh   # once
./scripts/dh_download.sh                 # every analysis archive
./scripts/dh_download.sh selection stats # only some of them
```

| Name | Where it lands |
| --- | --- |
| `coverage` | `data/analysis/coverage/` |
| `metadata` | `data/analysis/metadata/` |
| `selection` | `data/<version>/analysis/selection/` |
| `stats` | `data/<version>/analysis/stats/` |
| `labels` | `data/<version>/analysis/labels/` |
| `verdicts` | `data/<version>/analysis/` |
| `manifest` | `data/<version>/dataset/training/` |

## Notebooks

```bash
uv sync --group notebook
uv run --group notebook jupyter lab
```

- `notebooks/training_qualitative.ipynb`: one tile at a time, picked by latitude and longitude.
- `notebooks/training_quantitative.ipynb`: what the selection kept of every tile.
- `notebooks/evaluation_quantitative.ipynb`: the evaluation classes, where they lie, and what the instruments land on them.
- `notebooks/annotation_nomenclature.ipynb`: every labelled tile of the evaluation classes on the THEMIS mosaic, in draw order, to accept or reject.

## Uploading the annotation

The nomenclature annotation notebook writes its verdicts to `data/<version>/analysis/verdicts.json`. Upload them, then select again so the draw skips the rejected tiles and training holds them out:

```bash
uv run --group digitalhub python scripts/dh_upload.py
uv run --group digitalhub python scripts/analysis_pipeline.py only_stats=true dh=true
```

## Benchmark labels

The SWIM ice labels and the lava flow build live in [mars-multisensor-benchmark](https://github.com/andreablushi/mars-multisensor-benchmark), which reads this repo's grid, selection and coverage and builds with its builder. Run its scripts after a new selection.
