param(
    [string]$RunRoot = "F:\road_grid_runs\optimization_ablation\e2_convnextv2_grid_fpn_weighted_320x560",
    [int[]]$Folds = @(0, 1, 2, 3, 4),
    [string]$Python = ".\.venv\Scripts\python.exe",
    [string]$TrainConfig = "configs\train_grid_convnextv2_fpn_320x560.yaml",
    [string]$TemplatePath = "..\Dataset\competition_public_phase_a_20260414\submission_templates\phase_a_submission_template.csv",
    [int]$ImageHeight = 320,
    [int]$ImageWidth = 560,
    [int]$BatchSize = 1,
    [int]$ValBatchSize = 1,
    [int]$NumWorkers = 2,
    [int]$TrainMaxEpochs = 0
)

$ErrorActionPreference = "Continue"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $ProjectRoot

$env:HF_HOME = "F:\hf-cache-road-grid"
$env:TORCH_HOME = "F:\torch-cache-road-grid"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

$runnerDir = Join-Path $RunRoot "convnext_fpn_5fold_runner"
New-Item -ItemType Directory -Force -Path $runnerDir | Out-Null
$masterLog = Join-Path $runnerDir "master.log"

function Write-RunnerLog {
    param([string]$Message)
    $line = "{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    $line | Tee-Object -FilePath $masterLog -Append
}

function Invoke-CheckedPython {
    param(
        [string[]]$Arguments,
        [string]$StdOut,
        [string]$StdErr
    )
    Write-RunnerLog ("RUN python " + ($Arguments -join " "))
    & $Python @Arguments > $StdOut 2> $StdErr
    if ($LASTEXITCODE -ne 0) {
        Write-RunnerLog "FAILED exit=$LASTEXITCODE stdout=$StdOut stderr=$StdErr"
        throw "Python command failed with exit code $LASTEXITCODE. See $StdErr"
    }
}

function Get-BestCheckpoint {
    param([int]$Fold)
    $ckptDir = Join-Path $RunRoot ("checkpoints\fold_{0}" -f $Fold)
    if (-not (Test-Path $ckptDir)) {
        throw "Checkpoint directory not found: $ckptDir"
    }
    $ckpts = Get-ChildItem $ckptDir -Filter "epoch=*.ckpt"
    if (-not $ckpts) {
        throw "No epoch checkpoints found in $ckptDir"
    }
    $scored = foreach ($ckpt in $ckpts) {
        $score = -1.0
        if ($ckpt.BaseName -match "val_macro_f1=([0-9.]+)") {
            $score = [double]$Matches[1]
        }
        [PSCustomObject]@{ Path = $ckpt.FullName; Score = $score; LastWriteTime = $ckpt.LastWriteTime }
    }
    return ($scored | Sort-Object -Property @{ Expression = { $_.Score }; Descending = $true }, @{ Expression = { $_.LastWriteTime }; Descending = $true } | Select-Object -First 1).Path
}

function Test-FoldMetrics {
    param([int]$Fold)
    return Test-Path (Join-Path $RunRoot ("oof\fold_{0}\metrics.json" -f $Fold))
}

function Test-FoldInference {
    param([int]$Fold)
    return (Test-Path (Join-Path $RunRoot ("infer_phase_a_fold{0}\submission.csv" -f $Fold))) -and
        (Test-Path (Join-Path $RunRoot ("infer_phase_a_fold{0}\probs.npy" -f $Fold)))
}

$commonTrainOverrides = @(
    "output_dir=$($RunRoot.Replace('\', '/'))",
    "data.image_height=$ImageHeight",
    "data.image_width=$ImageWidth",
    "data.batch_size=$BatchSize",
    "data.val_batch_size=$ValBatchSize",
    "data.num_workers=$NumWorkers",
    "train.accelerator=gpu",
    "train.devices=1",
    "train.strategy=auto",
    "train.deterministic=false",
    "train.enable_progress_bar=false"
)
if ($TrainMaxEpochs -gt 0) {
    $commonTrainOverrides += "train.max_epochs=$TrainMaxEpochs"
}

$commonInferOverrides = @(
    "data.image_height=$ImageHeight",
    "data.image_width=$ImageWidth",
    "data.val_batch_size=$ValBatchSize",
    "data.num_workers=$NumWorkers",
    "model.pretrained=false",
    "infer.tta_hflip=true",
    "infer.tta_sizes=[[320,560],[384,672]]"
)

Write-RunnerLog "Starting ConvNeXtV2 FPN 5-fold run. RunRoot=$RunRoot Folds=$($Folds -join ',')"

foreach ($fold in $Folds) {
    if (-not (Test-FoldMetrics -Fold $fold)) {
        Write-RunnerLog "Training fold $fold"
        Invoke-CheckedPython `
            -Arguments (@("-m", "src.cli", "train", "--config", $TrainConfig, "--fold", [string]$fold) + $commonTrainOverrides) `
            -StdOut (Join-Path $runnerDir ("fold_{0}_train.stdout.log" -f $fold)) `
            -StdErr (Join-Path $runnerDir ("fold_{0}_train.stderr.log" -f $fold))
    } else {
        Write-RunnerLog "Fold $fold OOF metrics exist. Skipping training."
    }

    $bestCkpt = Get-BestCheckpoint -Fold $fold
    Write-RunnerLog "Best checkpoint for fold ${fold}: $bestCkpt"

    $inferDir = Join-Path $RunRoot ("infer_phase_a_fold{0}" -f $fold)
    New-Item -ItemType Directory -Force -Path $inferDir | Out-Null
    $submission = Join-Path $inferDir "submission.csv"
    $probs = Join-Path $inferDir "probs.npy"
    if (-not (Test-FoldInference -Fold $fold)) {
        Invoke-CheckedPython `
            -Arguments (@("-m", "src.cli", "infer", "--config", $TrainConfig, "--ckpt", $bestCkpt, "--out", $submission) + $commonInferOverrides + @("infer.probs_path=$($probs.Replace('\', '/'))")) `
            -StdOut (Join-Path $runnerDir ("fold_{0}_infer.stdout.log" -f $fold)) `
            -StdErr (Join-Path $runnerDir ("fold_{0}_infer.stderr.log" -f $fold))
    } else {
        Write-RunnerLog "Fold $fold Phase A inference exists. Skipping inference."
    }

    $validateCode = "from src.utils.submission import validate_submission_csv; validate_submission_csv(r'$submission', template_path=r'$TemplatePath'); print('submission ok')"
    Invoke-CheckedPython `
        -Arguments @("-c", $validateCode) `
        -StdOut (Join-Path $runnerDir ("fold_{0}_submission_validate.stdout.log" -f $fold)) `
        -StdErr (Join-Path $runnerDir ("fold_{0}_submission_validate.stderr.log" -f $fold))
}

$ensembleDir = Join-Path $RunRoot "ensemble_5fold"
New-Item -ItemType Directory -Force -Path $ensembleDir | Out-Null
$ensembleInputs = foreach ($fold in $Folds) { Join-Path $RunRoot ("infer_phase_a_fold{0}\probs.npy" -f $fold) }
$ensembleSubmission = Join-Path $ensembleDir "submission.csv"
$ensembleProbs = Join-Path $ensembleDir "probs.npy"
Invoke-CheckedPython `
    -Arguments (@("-m", "src.cli", "ensemble", "--config", $TrainConfig, "--inputs") + $ensembleInputs + @("--out", $ensembleSubmission, "--out-probs", $ensembleProbs) + $commonInferOverrides) `
    -StdOut (Join-Path $runnerDir "ensemble.stdout.log") `
    -StdErr (Join-Path $runnerDir "ensemble.stderr.log")

$calibrationDir = Join-Path $RunRoot "calibration_5fold"
New-Item -ItemType Directory -Force -Path $calibrationDir | Out-Null
$oofProbs = foreach ($fold in $Folds) { Join-Path $RunRoot ("oof\fold_{0}\oof_probs.npy" -f $fold) }
$oofTargets = foreach ($fold in $Folds) { Join-Path $RunRoot ("oof\fold_{0}\oof_targets.npy" -f $fold) }
Invoke-CheckedPython `
    -Arguments (@("-m", "src.cli", "calibrate", "--config", $TrainConfig, "--oof-probs") + $oofProbs + @("--oof-targets") + $oofTargets + @("--phase-probs", $ensembleProbs, "--out-dir", $calibrationDir, "--out", (Join-Path $calibrationDir "submission_calibrated.csv"), "--out-probs", (Join-Path $calibrationDir "probs_calibrated.npy") ) + $commonInferOverrides) `
    -StdOut (Join-Path $runnerDir "calibration.stdout.log") `
    -StdErr (Join-Path $runnerDir "calibration.stderr.log")

$summaryCode = @"
import json
from pathlib import Path

root = Path(r'$RunRoot')
items = []
for path in sorted((root / 'oof').glob('fold_*/metrics.json')):
    metrics = json.loads(path.read_text(encoding='utf-8'))
    items.append({'fold': path.parent.name, **metrics})
summary = {
    'folds': items,
    'mean_macro_f1': sum(x['macro_f1'] for x in items) / len(items) if items else None,
    'mean_accuracy': sum(x['accuracy'] for x in items) / len(items) if items else None,
    'ensemble_submission': str(root / 'ensemble_5fold' / 'submission.csv'),
    'ensemble_probs': str(root / 'ensemble_5fold' / 'probs.npy'),
    'calibrated_submission': str(root / 'calibration_5fold' / 'submission_calibrated.csv'),
}
(root / 'ensemble_5fold' / 'metrics_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2, ensure_ascii=False))
"@
Invoke-CheckedPython `
    -Arguments @("-c", $summaryCode) `
    -StdOut (Join-Path $runnerDir "summary.stdout.log") `
    -StdErr (Join-Path $runnerDir "summary.stderr.log")

Write-RunnerLog "ConvNeXtV2 FPN 5-fold run complete. Calibrated submission: $(Join-Path $calibrationDir 'submission_calibrated.csv')"
