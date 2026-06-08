# SRFT

This repository contains the cleaned code, experiment summaries, and selected visualizations for the SRFT table structure recognition pipeline.

The project is built on a local TATR-v1.1-Fin baseline and adds three modules:

- `FCSR`: financial cell semantic role recognition.
- `MDSCF`: multi-scale detection and structure correction fusion.
- `SG-HSSR`: semantic-guided header and spanning structure refinement.

## Repository Structure

```text
configs/                 Example local path configuration
data/                    Dataset placeholder; see data/README.md
docs/                    Project notes and paper-writing references
experiments/             Compact experiment reports and metric summaries
figures/paper_selected/  Selected figures for paper writing
models/                  Model placeholder; see models/README.md
scripts/                 Local pipeline entry scripts
src/                     Core implementation and evaluation scripts
```

The source code is organized by function:

```text
src/baseline/            TATR baseline inference and conversion
src/core/                Shared utilities
src/data_utils/          Data preparation and resource checks
src/evaluation/          Metrics, ablations, and runtime analysis
src/module_a_fcsr/       FCSR semantic role module
src/module_b_mdscf/      MDSCF structure fusion module
src/module_c_sg_hssr/    SG-HSSR header/spanning refinement module
src/visualization/       Figure generation scripts
src/external/            Optional converters for external model outputs
```

The experiment summaries are organized as:

```text
experiments/main_results/           Main comparison results
experiments/ablations/              Ablation and subset analyses
experiments/module_details/         Per-module implementation and diagnostic summaries
experiments/runtime/                Runtime and resource summaries
```

The retained experiment files focus on the local TATR baseline, SRFT results, and SRFT ablation studies.

## Data and Models

Large datasets and model weights are intentionally not included in this repository.

Please prepare the dataset and model files locally according to:

- `data/README.md`
- `models/README.md`
- `configs/paths.example.yaml`

## Environment

Install the Python dependencies with:

```bash
pip install -r requirements.txt
```

The PowerShell entry scripts are stored under:

```text
scripts/
```

## Selected Visualizations

The paper-selected figures are:

```text
figures/paper_selected/module_a_fcsr.png
figures/paper_selected/module_b_mdscf.png
figures/paper_selected/module_c_sg_hssr.png
```

## Notes

Full prediction JSON files, raw dataset files, model checkpoints, logs, and bulk visualization outputs are excluded to keep the repository lightweight and suitable for GitHub.


