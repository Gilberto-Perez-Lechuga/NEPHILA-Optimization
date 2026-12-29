# NEPHILA — research code release candidate

**Private prepublication candidate. Not yet published or assigned a software license.**

Author: Gilberto Pérez-Lechuga, Instituto Tecnológico de Ciudad Madero, Tecnológico Nacional de México.

Companion to *NEPHILA: A Bio-Inspired Optimization Algorithm Based on Adaptive Interception Dynamics and Learning-Guided Search* (revised manuscript submitted to Evolutionary Intelligence).

## Contents and provenance

- `nephila/continuous.py`: importable extraction following the historical 51-node recovery protocol, followed by the verbatim certified calibrated optimizer. Original, RBF and Lite configurations are available. `configs/NEPHILA_Frozen_Configuration.json` is unchanged and includes validation seeds.
- `nephila/tsp.py`: 47 historical notebook definitions, in their original order, plus corrected GA-2opt from cell index 121. The two historical copies of the core notebook have identical extracted definitions. Repeated definitions retain original ordering.
- `experiments/`: a convenience runner for the frozen continuous variants and portable wrappers of the exact selected TSP experiment cells (eil51, other TSPLIB instances, budget sensitivity, ablation and NN-2opt). These wrappers use new output paths and are not certified by a full replay.
- `comparators/`: recovered historical L-SHADE, iCSPM and CS-HDP implementation files with configuration records. Other continuous comparators are in `nephila/continuous.py`; the synthetic TSP comparison source is in `archive/`.
- `archive/`: source-only historical notebooks, the original continuous source and execution transcript, and the dependency snapshot. These preserve research history, including diagnostic/failed cells and absolute historical Colab paths; **do not run all historical cells sequentially**. `.py.txt` files are preserved source, not importable modules. Archived notebook outputs were cleared; evidence summaries are separate.
- `evidence/`: selected verbatim historical CSVs and saved TSP text output; these are archival results, not fresh computations.
- `PROVENANCE.json`: source hashes and extraction decisions.

## Installation and examples

From the extracted directory, use a fresh Python environment. The continuous dependency pins come from the historical snapshot; TSPLIB uses a separate requirements file because it depends on NetworkX 2.8.8. Full reproduction requires matching historical library versions and platform where available; runtime can vary. The exact TSP NumPy/pandas/SciPy version was not independently established.

```sh
python -m venv .venv-continuous
source .venv-continuous/bin/activate
python -m pip install -r requirements-continuous.txt
python -m experiments.continuous_frozen --variant NEPHILA-RBF --function Sphere --output outputs/sphere_example.json
```

The example executes one frozen seed. `--all-seeds` uses the 30 documented validation seeds (the historical original architecture's comparison seed schedule must be checked separately before making claims of exact reproduction). The full continuous robustness pipeline is preserved as historical source and protocols, not a single fully replayable command. The convenience runner does not reproduce every continuous table or the historical advanced/baseline comparison automatically.

For TSP, obtain the original TSPLIB `.tsp` instances `eil51`, `berlin52`, `kroA100`, `ch150` from an authorized TSPLIB source and place them in `data/`. The instance files are not included. This package does not assert a right to redistribute third-party data.

```sh
python -m venv .venv-tsp
source .venv-tsp/bin/activate
python -m pip install -r requirements-tsp.txt
python -m experiments.tsp_eil51 --data-dir data --output outputs/eil51
python -m experiments.tsp_multi --data-dir data --output outputs/multi
python -m experiments.tsp_budget --data-dir data --output outputs/budget
python -m experiments.tsp_ablation --data-dir data --output outputs/ablation
python -m experiments.nn_2opt --data-dir data --output outputs/nn_2opt
```

Each TSP command executes the original experimental run counts and may take substantial time. Use new or empty output directories. The TSPLIB instance reader preserves integer EUC_2D distances; the nearest-neighbor benchmark retains its own historical reader. Run counts, budgets, algorithm bodies and seeds are unchanged in the extracted cells.

## Validation status and limitations

The original backup SHA-256 matches its archived certification; the outer and nested ZIP CRC checks passed. The source hashes and TSP notebook output summaries were verified against the archived record. Static syntax and import-level checks for the portable core are recorded in `VALIDATION.md`. No reported experiments were rerun, so exact end-to-end numerical reproducibility has not yet been demonstrated for these portable wrappers. The package lacks separate TSPLIB data files and a complete one-command continuous robustness workflow. Historical notebooks and transcripts may reference external checkpoint files and contain failed drafts. Two unused historical diagnostic/auxiliary call paths still require session globals (see `VALIDATION.md`); the provided main runner imports do not use these paths. This is a review candidate rather than a claim that every published result has been independently reproduced.

Before public release: confirm licensing and author approval, inspect archival material and third-party comparator provenance, decide which archival assets to publish, verify dependencies, and verify an anonymous public download. Do not cite this candidate as a public repository.
