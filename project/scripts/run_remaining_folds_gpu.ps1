param(
    [string]$RunRoot = "F:\road_grid_runs\convnextv2_fold0_gpu_10epoch_224x392",
    [int[]]$Folds = @(1, 2, 3, 4),
    [string]$Python = ".\.venv\Scripts\python.exe",
    [string]$TrainConfig = "configs\train_grid_convnextv2.yaml",
    [string]$InferConfig = "configs\infer.yaml",
    [string]$TemplatePath = "..\Dataset\competition_public_phase_a_20260414\submission_templates\phase_a_submission_template.csv"
)

$ErrorActionPreference = "Continue"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $ProjectRoot

$env:HF_HOME = "F:\hf-cache-road-grid"
$env:TORCH_HOME = "F:\torch-cache-road-grid"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$runnerDir = Join-Path $RunRoot "remaining_folds_runner"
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
    "data.image_height=224",
    "data.image_width=392",
    "data.batch_size=1",
    "data.val_batch_size=1",
    "data.num_workers=0",
    "model.pretrained=false",
    "train.max_epochs=10",
    "train.accelerator=gpu",
    "train.devices=1",
    "train.strategy=auto",
    "train.deterministic=false",
    "train.enable_progress_bar=false"
)

$commonInferOverrides = @(
    "data.image_height=224",
    "data.image_width=392",
    "data.val_batch_size=1",
    "data.num_workers=0",
    "model.pretrained=false"
)

Write-RunnerLog "Starting remaining folds. RunRoot=$RunRoot Folds=$($Folds -join ',')"

foreach ($fold in $Folds) {
    if (-not (Test-FoldMetrics -Fold $fold)) {
        $hasCheckpoint = $false
        try {
            $bestCkpt = Get-BestCheckpoint -Fold $fold
            $hasCheckpoint = $true
        } catch {
            $hasCheckpoint = $false
        }

        if ($hasCheckpoint) {
            Write-RunnerLog "Fold $fold has checkpoint but no OOF metrics. Running validate/OOF without retraining: $bestCkpt"
            $validateStdOut = Join-Path $runnerDir ("fold_{0}_validate_oof.stdout.log" -f $fold)
            $validateStdErr = Join-Path $runnerDir ("fold_{0}_validate_oof.stderr.log" -f $fold)
            Invoke-CheckedPython -Arguments (@("-m", "src.cli", "validate", "--config", $TrainConfig, "--ckpt", $bestCkpt, "--fold", [string]$fold) + $commonTrainOverrides) -StdOut $validateStdOut -StdErr $validateStdErr
        } else {
            Write-RunnerLog "Training fold $fold"
            $trainStdOut = Join-Path $runnerDir ("fold_{0}_train.stdout.log" -f $fold)
            $trainStdErr = Join-Path $runnerDir ("fold_{0}_train.stderr.log" -f $fold)
            Invoke-CheckedPython -Arguments (@("-m", "src.cli", "train", "--config", $TrainConfig, "--fold", [string]$fold) + $commonTrainOverrides) -StdOut $trainStdOut -StdErr $trainStdErr
        }
    } else {
        Write-RunnerLog "Fold $fold OOF metrics already exist. Skipping training/validation."
    }

    $bestCkpt = Get-BestCheckpoint -Fold $fold
    Write-RunnerLog "Best fold $fold checkpoint: $bestCkpt"

    $inferDir = Join-Path $RunRoot ("infer_phase_a_fold{0}" -f $fold)
    New-Item -ItemType Directory -Force -Path $inferDir | Out-Null
    $inferStdOut = Join-Path $runnerDir ("fold_{0}_infer.stdout.log" -f $fold)
    $inferStdErr = Join-Path $runnerDir ("fold_{0}_infer.stderr.log" -f $fold)
    $submission = Join-Path $inferDir "submission.csv"
    $probs = Join-Path $inferDir "probs.npy"
    if (-not (Test-FoldInference -Fold $fold)) {
        Invoke-CheckedPython -Arguments (@(
                "-m", "src.cli", "infer",
                "--config", $InferConfig,
                "--ckpt", $bestCkpt,
                "--out", $submission
            ) + $commonInferOverrides + @("infer.probs_path=$($probs.Replace('\', '/'))")) -StdOut $inferStdOut -StdErr $inferStdErr
    } else {
        Write-RunnerLog "Fold $fold inference already exists. Skipping inference."
    }

    $validateCode = "from src.utils.submission import validate_submission_csv; validate_submission_csv(r'$submission', template_path=r'$TemplatePath'); print('submission ok')"
    Invoke-CheckedPython -Arguments @("-c", $validateCode) -StdOut (Join-Path $runnerDir ("fold_{0}_validate.stdout.log" -f $fold)) -StdErr (Join-Path $runnerDir ("fold_{0}_validate.stderr.log" -f $fold))
    Write-RunnerLog "Fold $fold inference validated"
}

$ensembleDir = Join-Path $RunRoot "ensemble_5fold"
New-Item -ItemType Directory -Force -Path $ensembleDir | Out-Null
$ensembleInputs = @((Join-Path $RunRoot "infer_phase_a\probs.npy"))
foreach ($fold in 1..4) {
    $ensembleInputs += (Join-Path $RunRoot ("infer_phase_a_fold{0}\probs.npy" -f $fold))
}

$ensembleStdOut = Join-Path $runnerDir "ensemble.stdout.log"
$ensembleStdErr = Join-Path $runnerDir "ensemble.stderr.log"
$ensembleSubmission = Join-Path $ensembleDir "submission.csv"
$ensembleProbs = Join-Path $ensembleDir "probs.npy"
Invoke-CheckedPython -Arguments (@(
        "-m", "src.cli", "ensemble",
        "--config", $InferConfig,
        "--inputs"
    ) + $ensembleInputs + @(
        "--out", $ensembleSubmission,
        "--out-probs", $ensembleProbs
    ) + $commonInferOverrides) -StdOut $ensembleStdOut -StdErr $ensembleStdErr

$validateEnsembleCode = "from src.utils.submission import validate_submission_csv; validate_submission_csv(r'$ensembleSubmission', template_path=r'$TemplatePath'); print('submission ok')"
Invoke-CheckedPython -Arguments @("-c", $validateEnsembleCode) -StdOut (Join-Path $runnerDir "ensemble_validate.stdout.log") -StdErr (Join-Path $runnerDir "ensemble_validate.stderr.log")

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
}
(root / 'ensemble_5fold' / 'metrics_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
"@
Invoke-CheckedPython -Arguments @("-c", $summaryCode) -StdOut (Join-Path $runnerDir "summary.stdout.log") -StdErr (Join-Path $runnerDir "summary.stderr.log")

Write-RunnerLog "All remaining folds complete. Ensemble: $ensembleSubmission"
