$ErrorActionPreference = "Stop"

$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:OMP_NUM_THREADS = "1"
$RepoRoot = Resolve-Path "$PSScriptRoot\.."
$env:PYTHONPATH = "$RepoRoot\src;$env:PYTHONPATH"

$Python = $env:TATR_A_PYTHON
if (-not $Python) {
  $Python = "C:\Python\Python312\python.exe"
}

function Invoke-TatrPython {
  & $Python @args
  if ($LASTEXITCODE -ne 0) {
    throw "python failed: $args"
  }
}

Invoke-TatrPython `
  src/data_utils/inspect_resources.py `
  --model_dir models/table-transformer-structure-recognition-v1.1-fin `
  --data_dir data/FinTabNet.c `
  --out logs/resource_check.md

Invoke-TatrPython `
  src/data_utils/prepare_fintabnetc.py `
  --data_dir data/FinTabNet.c `
  --out_manifest data/FinTabNet.c/small_manifest.json `
  --out_gt data/FinTabNet.c/annotations/gt_test_converted.json `
  --max_samples 50

Invoke-TatrPython `
  src/baseline/run_tatr_baseline.py `
  --model_dir models/table-transformer-structure-recognition-v1.1-fin `
  --manifest data/FinTabNet.c/small_manifest.json `
  --out experiments/baseline/baseline_predictions.json `
  --local_files_only

Invoke-TatrPython `
  src/module_a_fcsr/build_role_dataset.py `
  --input data/FinTabNet.c/annotations/gt_test_converted.json `
  --out experiments/module_a/cells_with_weak_roles.csv `
  --summary experiments/module_a/weak_role_summary.json

Invoke-TatrPython `
  src/module_a_fcsr/run_role_ablation.py `
  --dataset experiments/module_a/cells_with_weak_roles.csv `
  --out_root experiments/module_a `
  --epochs 30 `
  --batch_size 64 `
  --learning_rate 0.001 `
  --seed 42

$FullModelPath = Get-Content experiments/module_a/full_a_model_path.txt -Raw
$FullModelPath = $FullModelPath.Trim()

Invoke-TatrPython `
  src/module_a_fcsr/attach_words_to_predictions.py `
  --input experiments/baseline/baseline_predictions.json `
  --data_dir data/FinTabNet.c `
  --out experiments/module_a/baseline_predictions_with_text.json

Invoke-TatrPython `
  src/module_a_fcsr/predict_roles.py `
  --model $FullModelPath `
  --input_json experiments/module_a/baseline_predictions_with_text.json `
  --out_json experiments/module_a/tatr_with_roles.json `
  --out_csv experiments/module_a/tatr_cells_with_roles.csv

@"
# Module A Pipeline Run

- Python: `$Python`
- Resource check: `logs/resource_check.md`
- Weak role dataset: `experiments/module_a/cells_with_weak_roles.csv`
- Role ablation summary: `experiments/module_a/role_ablation_summary.csv`
- Full A model: `$FullModelPath`
- TATR baseline with recovered text: `experiments/module_a/baseline_predictions_with_text.json`
- TATR with roles: `experiments/module_a/tatr_with_roles.json`
- B module: not used in this A-only pipeline
"@ | Set-Content -Encoding UTF8 logs/module_a_run_log.md


