# Reproducibility guide

The public release supports property prediction, model training, and multi-objective search. Generator training uses the public PubChem and BRICS500 corpus described in the [data guide](DATA.md), so it does not reconstruct the manuscript's BRICS dataset.

## Install and verify the data

Run the commands from the repository root with Python 3.11. Download `ester-oil-data-v1.0.0.tar.gz` from [Zenodo](https://doi.org/10.5281/zenodo.23915182) to that directory first.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r environments/requirements-qsar.txt
python -m pip install -e . --no-deps

mkdir -p data
tar -xzf ester-oil-data-v1.0.0.tar.gz -C data
DATA_ROOT=data/ester-oil-data-v1.0.0
python -m ester_oil verify-data --data-root "$DATA_ROOT"
```

The [QSPR requirements](../environments/requirements-qsar.txt) pin PyTorch 2.5.1 and RDKit 2023.9.6. The [generation requirements](../environments/requirements-generation.txt) also pin JAX and jaxlib 0.4.28 and Flax 0.8.3. See the [tested CPU environment](../environments/tested-environment.json) for the full version snapshot.

## Predict and train a property model

Predict the dielectric constant of ethyl octanoate with the archived communicative message-passing neural network (CMPNN), then try a one-epoch training check.

```bash
python -m ester_oil predict --task dielectric_constant \
  --checkpoint "$DATA_ROOT/pretrained/qsar/dielectric_constant/communicative_mpnn.pt" \
  --smiles 'CCCCCCCC(=O)OCC' --output runs/dielectric-prediction.csv

python -m ester_oil train --task dielectric_constant --model communicative_mpnn \
  --data-root "$DATA_ROOT" --output runs/dielectric-smoke --smoke
```

For batch prediction, use `--input molecules.csv` instead of `--smiles` and include a `canonical_smiles` column. Omit `--smoke` for standard training. See the [experiment registry](../configs/experiments.json) for all 13 task and model combinations. Use fresh output paths when rerunning commands.

## Train the generator and run the search

The `all` stage prepares and splits the structures, trains an autoencoder (AE), encodes its training split, and trains a diffusion transformer (DiT). Use `--smoke` with a separate work directory to check the training pipeline with a small model and a small subset of the data.

```bash
python -m pip install -r environments/requirements-generation.txt
export JAX_PLATFORMS=cpu
GEN_RUN=runs/generation
python -m ester_oil.generation all --data-root "$DATA_ROOT" --work "$GEN_RUN"

python scripts/make_design_config.py --generation-run "$GEN_RUN" \
  --data-root "$DATA_ROOT" --output runs/design-config.json
python -m ester_oil design --config runs/design-config.json --output runs/design
```

The [search template](../configs/design.json) specifies 30 generations of constrained NSGA-II. The objectives are to maximize flash point and minimize dynamic viscosity and dielectric constant. The search uses CMPNN for the dielectric objective and writes the final population and scores to `runs/design/diffusion_evo_opt.pkl`.

See [validation results](VALIDATION.md) for the scope of the CPU smoke tests.
