$ErrorActionPreference = "Stop"

$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:OMP_NUM_THREADS = "1"
$RepoRoot = Resolve-Path "$PSScriptRoot\.."
$env:PYTHONPATH = "$RepoRoot\src;$env:PYTHONPATH"

$Python = $env:TATR_ABC_PYTHON
if (-not $Python) {
  $Python = "C:\Python\Python312\python.exe"
}

function Invoke-TatrPython {
  & $Python @args
  if ($LASTEXITCODE -ne 0) {
    throw "python failed: $args"
  }
}

$FullAModel = Get-Content experiments/module_a/full_a_model_path.txt -Raw
$FullAModel = $FullAModel.Trim()

Invoke-TatrPython `
  src/module_a_fcsr/attach_words_to_predictions.py `
  --input experiments/baseline_plus_B/corrected_predictions.json `
  --data_dir data/FinTabNet.c `
  --out experiments/abc/b_predictions_with_text.json

Invoke-TatrPython `
  src/module_a_fcsr/predict_roles.py `
  --model $FullAModel `
  --input_json experiments/abc/b_predictions_with_text.json `
  --out_json experiments/abc/b_plus_a_predictions.json `
  --out_csv experiments/abc/b_plus_a_cells_with_roles.csv

Invoke-TatrPython `
  src/module_c_sg_hssr/refine_headers.py `
  --input experiments/abc/b_plus_a_predictions.json `
  --out experiments/abc/baseline_plus_A_B_C_predictions.json `
  --summary experiments/abc/abc_summary.json

Invoke-TatrPython `
  src/evaluation/evaluate.py `
  --gt data/FinTabNet.c/annotations/gt_test_converted.json `
  --pred experiments/baseline/baseline_predictions.json `
  --pred_b experiments/abc/baseline_plus_A_B_C_predictions.json `
  --ablation_dir experiments/no_ablation_for_abc `
  --out experiments/abc/baseline_vs_abc_metrics.csv

Invoke-TatrPython `
  -c "import csv; p='experiments/abc/baseline_vs_abc_metrics.csv'; rows=list(csv.DictReader(open(p, encoding='utf-8'))); [r.update({'Method':'TATR + A + B + C'}) for r in rows if r.get('Method')=='TATR + MSF-B']; f=open(p,'w',encoding='utf-8',newline=''); w=csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows); f.close()"

Invoke-TatrPython `
  src/module_c_sg_hssr/build_raw_tatr_baseline.py `
  --input experiments/abc/b_plus_a_predictions.json `
  --out experiments/abc/raw_b_header_spanning_baseline.json `
  --summary experiments/abc/raw_b_header_spanning_baseline_summary.json

Invoke-TatrPython `
  src/module_c_sg_hssr/evaluate_headers.py `
  --gt data/FinTabNet.c/annotations/gt_test_converted.json `
  --pred experiments/abc/raw_b_header_spanning_baseline.json `
  --out experiments/abc/raw_b_header_spanning_metrics.csv `
  --per_table experiments/abc/raw_b_header_spanning_by_table.csv

Invoke-TatrPython `
  src/module_c_sg_hssr/evaluate_headers.py `
  --gt data/FinTabNet.c/annotations/gt_test_converted.json `
  --pred experiments/abc/baseline_plus_A_B_C_predictions.json `
  --out experiments/abc/abc_header_spanning_metrics.csv `
  --per_table experiments/abc/abc_header_spanning_by_table.csv

@"
# ABC Pipeline Run

- Python: `$Python`
- Full A model: `$FullAModel`
- B input: `experiments/baseline_plus_B/corrected_predictions.json`
- ABC output: `experiments/abc/baseline_plus_A_B_C_predictions.json`
- Main metrics: `experiments/abc/baseline_vs_abc_metrics.csv`
- Header/spanning metrics: `experiments/abc/abc_header_spanning_metrics.csv`
"@ | Set-Content -Encoding UTF8 logs/abc_run_log.md


