# Ester Oil Molecular Design

Use this project to screen ester molecules before deciding which ones to test. Give it a SMILES string (a text representation of a molecule) to estimate its flash point, dynamic viscosity, or dielectric constant. If you're looking for new molecules, you can train a generator to propose them. The included search compares candidates on three goals that can compete with one another: higher flash point, lower dynamic viscosity, and lower dielectric constant.

## Try a flash-point prediction

This example runs on a CPU with a model that's already been trained. Start with **Python 3.11**.

```bash
git clone https://github.com/chenshuohang/ester-oil-design.git
cd ester-oil-design

python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install -r environments/requirements-qsar.txt
python -m pip install -e . --no-deps
```

Download `ester-oil-data-v1.0.0.tar.gz` from the [Zenodo dataset](https://doi.org/10.5281/zenodo.23915182) and put it in the repository folder. From that folder, unpack and verify the data, then predict the flash point of ethyl octanoate.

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

Open `runs/flash-point.csv` and look for `flash_point_K`. To predict a batch of molecules, replace `--smiles ...` with `--input molecules.csv` and give the CSV a `canonical_smiles` column. Choose a new output filename when you rerun a prediction.

## Train a property model

This command trains a small flash-point model for one epoch so you can check that everything works. Remove `--smoke` to train on the full table, and use a fresh output folder for each run.

```bash
python -m ester_oil train --task flash_point --model ecfp \
  --data-root "$DATA_ROOT" --output runs/flash-point-smoke --smoke
```

The [experiment list](configs/experiments.json) shows all 13 model configurations for flash point (K), dynamic viscosity (Pa·s, at a given temperature and pressure), and dielectric constant (no units).

## Design new molecules

Install the [generation dependencies](environments/requirements-generation.txt) with `python -m pip install -r environments/requirements-generation.txt`. The workflow trains an autoencoder to represent molecules, then a diffusion model to propose new ones. Run `python -m ester_oil.generation --help` for the training steps. Once trained, use [the search setup script](scripts/make_design_config.py) to pair the generator with the property models and run `python -m ester_oil design --help` for the search options.

## Data and validation

- **GitHub has the code. Zenodo has the data and weights.** The download includes the property tables, PubChem and BRICS500 structures for generator training, and 13 property-model checkpoints. It does not include pretrained generator weights. Not every property record is a direct measurement. See the [data notes](docs/DATA.md) for sources, columns, and units.
- **What has been tested?** Small CPU runs checked all 13 property model configurations and the train-to-search pipeline. Full-scale training and GPU runs weren't rerun for this release, and the small generator test did not produce valid new molecules. See the [validation results](docs/VALIDATION.md) and [reproducibility notes](docs/REPRODUCIBILITY.md).
- **Reusing the work?** Cite the [versioned dataset on Zenodo](https://doi.org/10.5281/zenodo.23915182) if you use it. For code provenance and licensing, see the [third-party notices](THIRD_PARTY_NOTICES.md).
