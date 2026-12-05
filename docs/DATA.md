# Data archive

Download `ester-oil-data-v1.0.0.tar.gz` from the [versioned Zenodo record](https://doi.org/10.5281/zenodo.23915182). The paths below are relative to the extracted archive directory.

| Contents | File or directory | Coverage |
| --- | --- | --- |
| Compound and property tables | `properties/processed/compound_master.csv` and `property_observations.csv` in the same directory | 610 compounds and 17,761 observations |
| Flash point | `properties/processed/oil_like_multitask.csv` and `properties/tasks/flash_point/` | 189 labeled compounds in the training table and 210 rows in the observation table |
| Dynamic viscosity | `properties/tasks/dynamic_viscosity/` | 10,549 observations for 223 compounds |
| Dielectric constant | `properties/tasks/dielectric_constant/` | 87 observations for 87 compounds |
| Filtered PubChem structures | `generation/pubchem_filtered_smiles.csv` | 295,242 structures |
| BRICS500 structures | `generation/brics500_seed_structures.csv`, `brics500_generated_smiles.smi`, and `brics500_filtered_smiles.csv` in the same directory | Seed list, unfiltered SMILES, and filtered CSV |
| Pretrained property models | `pretrained/qsar/` and `pretrained/catalog.json` | 13 QSPR checkpoints, their metrics, and provenance |

The public generator-training corpus pairs the filtered PubChem structures with BRICS500 (507 seeds and 72,576 filtered structures), which is distinct from the BRICS subset reported in Methods 2.2 and Fig. 2 (161 seeds and 17,102 filtered structures).

`table_schema.json` lists the columns and row counts for each CSV. `manifest.json` and `SHA256SUMS` document file integrity. The archive provides inputs for training the molecular generator, but does not include pretrained generator weights.

## Key fields and units

| Use | Fields |
| --- | --- |
| Structure and compound identity | `canonical_smiles` is the molecular structure and `compound_id` links observations to the compound table. |
| Flash point | `flash_point_K` is the training target in kelvin. |
| Dynamic viscosity | `temperature_K` and `pressure_kPa` specify the conditions. `log_dynamic_viscosity` is the natural logarithm of the numerical viscosity in Pa·s. Training uses 101.325 kPa when pressure is missing. |
| Dielectric constant | `property_value_si` is the dimensionless training target in the dielectric-constant table. |
| Generator inputs | Structure CSVs use `smiles` or `SMILES`. The preparation command also accepts `canonical_smiles`. |

Use `data_origin`, `source_name`, `source_doi_or_url`, and `notes` to trace individual observations. Not every record is a direct measurement. The Zenodo record lists CC BY 4.0 for the archive. See `properties/processed/source_registry.csv` for source-specific attribution and reuse terms.

See the [reproducibility guide](REPRODUCIBILITY.md) for installation and command examples.
