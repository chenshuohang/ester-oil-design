# Ester Oil Molecular Design

Command-line tools for predicting flash point, dynamic viscosity, and dielectric constant from SMILES. Dynamic viscosity predictions use a specified temperature and pressure. The repository also includes workflows for training a molecular generator and running a multi-objective search using property predictions.

## Quick start

Use Python 3.11.

```bash
git clone https://github.com/chenshuohang/ester-oil-design.git
cd ester-oil-design

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r environments/requirements-qsar.txt
python -m pip install -e . --no-deps
```

Download `ester-oil-data-v1.0.0.tar.gz` from the [Zenodo dataset](https://doi.org/10.5281/zenodo.23915182) to the repository root. The example uses a checkpoint from the archive to predict the flash point of ethyl octanoate on a CPU.

```bash
mkdir -p data
tar -xzf ester-oil-data-v1.0.0.tar.gz -C data
DATA_ROOT=data/ester-oil-data-v1.0.0
python -m ester_oil verify-data --data-root "$DATA_ROOT"

python -m ester_oil predict --task flash_point \
  --checkpoint "$DATA_ROOT/pretrained/qsar/flash_point/ecfp.pt" \
  --smiles 'CCCCCCCC(=O)OCC' \
  --output runs/flash-point.csv
```

The `flash_point_K` column in `runs/flash-point.csv` gives the prediction in kelvin. For batch prediction, replace `--smiles ...` with `--input molecules.csv` and include a `canonical_smiles` column. Use a new output path for each run.

## Train a property model

Run a one-epoch training example from the same shell.

```bash
python -m ester_oil train --task flash_point --model ecfp \
  --data-root "$DATA_ROOT" --output runs/flash-point-smoke --smoke
```

Omit `--smoke` to use the standard training configuration. Use a new output directory for each training run. See the [experiment list](configs/experiments.json) for the available task and model pairs.

## Molecular generation and search

Install the [generation dependencies](environments/requirements-generation.txt) with `python -m pip install -r environments/requirements-generation.txt`. Run `python -m ester_oil.generation --help` for the autoencoder and diffusion-model training stages. Use the [search configuration script](scripts/make_design_config.py) to pair the resulting generator checkpoints with the pretrained property models. See `python -m ester_oil design --help` for the search options.

## Data and documentation

- [Data sources, input formats, and units](docs/DATA.md)
- [Smoke-test results and validation scope](docs/VALIDATION.md)
- [Third-party code and licensing](THIRD_PARTY_NOTICES.md)

Cite the [versioned Zenodo record](https://doi.org/10.5281/zenodo.23915182) if you use the dataset.
