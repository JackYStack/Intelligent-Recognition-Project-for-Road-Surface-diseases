param(
    [string]$RunRoot = "F:\road_grid_runs\three_backbones_hr_5fold",
    [int[]]$Folds = @(0, 1, 2, 3, 4),
    [string]$Python = ".\.venv\Scripts\python.exe",
    [string]$TemplatePath = "..\Dataset\competition_public_phase_a_20260414\submission_templates\phase_a_submission_template.csv",
    [int]$ImageHeight = 640,
    [int]$ImageWidth = 1120,
    [int]$BatchSize = 8,
    [int]$ValBatchSize = 4,
    [int]$NumWorkers = 4,
    [int]$TrainMaxEpochs = 0
)

$ErrorActionPreference = "Continue"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..").Path
Set-Location $ProjectRoot

$env:HF_HOME = "F:\hf-cache-road-grid"
$env:TORCH_HOME = "F:\torch-cache-road-grid"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$backbones = @(
    [PSCustomObject]@{
        Name = "convnextv2"
        TrainConfig = "configs\train_grid_convnextv2.yaml"
        Backbone = "convnextv2_tiny.fcmae_ft_in22k_in1k"
        ModelType = "grid"
    },
    [PSCustomObject]@{
        Name = "swin"
        TrainConfig = "configs\train_grid_swin.yaml"
        Backbone = "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k"
        ModelType = "grid"
    },
    [PSCustomObject]@{
        Name = "segformer"
        TrainConfig = "configs\train_segformer.yaml"
        Backbone = "mit_b0"
        ModelType = "segformer"
    }
)

$runnerDir = Join-Path $RunRoot "three_backbones_runner"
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
    param(
        [string]$ModelRunRoot,
        [int]$Fold
    )
    $ckptDir = Join-Path $ModelRunRoot ("checkpoints\fold_{0}" -f $Fold)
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
    param(
        [string]$ModelRunRoot,
        [int]$Fold
    )
    return Test-Path (Join-Path $ModelRunRoot ("oof\fold_{0}\metrics.json" -f $Fold))
}

function Test-FoldInference {
    param(
        [string]$ModelRunRoot,
        [int]$Fold
    )
    return (Test-Path (Join-Path $ModelRunRoot ("infer_phase_a_fold{0}\submission.csv" -f $Fold))) -and
        (Test-Path (Join-Path $ModelRunRoot ("infer_phase_a_fold{0}\probs.npy" -f $Fold)))
}

function Get-TrainOverrides {
    param(
        [string]$ModelRunRoot,
        [PSCustomObject]$Spec
    )
    $overrides = @(
        "output_dir=$($ModelRunRoot.Replace('\\', '/'))",
        "data.image_height=$ImageHeight",
        "data.image_width=$ImageWidth",
        "data.batch_size=$BatchSize",
        "data.val_batch_size=$ValBatchSize",
        "data.num_workers=$NumWorkers",
        "model.type=$($Spec.ModelType)",
        "model.backbone_name=$($Spec.Backbone)",
        "train.accelerator=gpu",
        "train.devices=1",
        "train.strategy=auto",
        "train.deterministic=false",
        "train.enable_progress_bar=false"
    )
    if ($TrainMaxEpochs -gt 0) {
        $overrides += "train.max_epochs=$TrainMaxEpochs"
    }
    return $overrides
}

function Get-InferOverrides {
    param([PSCustomObject]$Spec)
    return @(
        "data.image_height=$ImageHeight",
        "data.image_width=$ImageWidth",
        "data.val_batch_size=$ValBatchSize",
        "data.num_workers=$NumWorkers",
        "model.type=$($Spec.ModelType)",
        "model.backbone_name=$($Spec.Backbone)",
        "model.pretrained=false"
    )
}

Write-RunnerLog "Starting three-backbone high-resolution training. RunRoot=$RunRoot Folds=$($Folds -join ',')"

foreach ($spec in $backbones) {
    $modelRunRoot = Join-Path $RunRoot $spec.Name
    New-Item -ItemType Directory -Force -Path $modelRunRoot | Out-Null

    $trainOverrides = Get-TrainOverrides -ModelRunRoot $modelRunRoot -Spec $spec
    $inferOverrides = Get-InferOverrides -Spec $spec

    Write-RunnerLog "=== Backbone $($spec.Name) ==="

    foreach ($fold in $Folds) {
        if (-not (Test-FoldMetrics -ModelRunRoot $modelRunRoot -Fold $fold)) {
            $hasCheckpoint = $false
            try {
                $bestCkpt = Get-BestCheckpoint -ModelRunRoot $modelRunRoot -Fold $fold
                $hasCheckpoint = $true
            } catch {
                $hasCheckpoint = $false
            }

            if ($hasCheckpoint) {
                Write-RunnerLog "Fold $fold has checkpoint but no OOF metrics. Running validate/OOF without retraining: $bestCkpt"
                $validateStdOut = Join-Path $runnerDir ("$($spec.Name)_fold_{0}_validate_oof.stdout.log" -f $fold)
                $validateStdErr = Join-Path $runnerDir ("$($spec.Name)_fold_{0}_validate_oof.stderr.log" -f $fold)
                $validateArgs = @("-m", "src.cli", "validate", "--config", $spec.TrainConfig, "--ckpt", $bestCkpt, "--fold", [string]$fold) + $trainOverrides
                Invoke-CheckedPython -Arguments $validateArgs -StdOut $validateStdOut -StdErr $validateStdErr
            } else {
                Write-RunnerLog "Training backbone $($spec.Name), fold $fold"
                $trainStdOut = Join-Path $runnerDir ("$($spec.Name)_fold_{0}_train.stdout.log" -f $fold)
                $trainStdErr = Join-Path $runnerDir ("$($spec.Name)_fold_{0}_train.stderr.log" -f $fold)
                $trainArgs = @("-m", "src.cli", "train", "--config", $spec.TrainConfig, "--fold", [string]$fold) + $trainOverrides
                Invoke-CheckedPython -Arguments $trainArgs -StdOut $trainStdOut -StdErr $trainStdErr
            }
        } else {
            Write-RunnerLog "Fold $fold OOF metrics already exist for $($spec.Name). Skipping training/validation."
        }

        $bestCkpt = Get-BestCheckpoint -ModelRunRoot $modelRunRoot -Fold $fold
        Write-RunnerLog ("Best checkpoint for {0} fold {1}: {2}" -f $spec.Name, $fold, $bestCkpt)

        $inferDir = Join-Path $modelRunRoot ("infer_phase_a_fold{0}" -f $fold)
        New-Item -ItemType Directory -Force -Path $inferDir | Out-Null
        $inferStdOut = Join-Path $runnerDir ("$($spec.Name)_fold_{0}_infer.stdout.log" -f $fold)
        $inferStdErr = Join-Path $runnerDir ("$($spec.Name)_fold_{0}_infer.stderr.log" -f $fold)
        $submission = Join-Path $inferDir "submission.csv"
        $probs = Join-Path $inferDir "probs.npy"

        if (-not (Test-FoldInference -ModelRunRoot $modelRunRoot -Fold $fold)) {
            $inferArgs = @(
                "-m", "src.cli", "infer",
                "--config", $spec.TrainConfig,
                "--ckpt", $bestCkpt,
                "--out", $submission
            ) + $inferOverrides + @("infer.probs_path=$($probs.Replace('\\', '/'))")
            Invoke-CheckedPython -Arguments $inferArgs -StdOut $inferStdOut -StdErr $inferStdErr
        } else {
            Write-RunnerLog "Fold $fold inference already exists for $($spec.Name). Skipping inference."
        }

        $validateCode = "from src.utils.submission import validate_submission_csv; validate_submission_csv(r'$submission', template_path=r'$TemplatePath'); print('submission ok')"
        $validateStdOut2 = Join-Path $runnerDir ("$($spec.Name)_fold_{0}_validate.stdout.log" -f $fold)
        $validateStdErr2 = Join-Path $runnerDir ("$($spec.Name)_fold_{0}_validate.stderr.log" -f $fold)
        Invoke-CheckedPython -Arguments @("-c", $validateCode) -StdOut $validateStdOut2 -StdErr $validateStdErr2
        Write-RunnerLog "Fold $fold inference validated for $($spec.Name)"
    }

    $backboneEnsembleDir = Join-Path $modelRunRoot "ensemble_5fold"
    New-Item -ItemType Directory -Force -Path $backboneEnsembleDir | Out-Null
    $ensembleInputs = foreach ($fold in $Folds) { Join-Path $modelRunRoot ("infer_phase_a_fold{0}\probs.npy" -f $fold) }
    $backboneSubmission = Join-Path $backboneEnsembleDir "submission.csv"
    $backboneProbs = Join-Path $backboneEnsembleDir "probs.npy"
    $backboneStdOut = Join-Path $runnerDir ("$($spec.Name)_ensemble.stdout.log")
    $backboneStdErr = Join-Path $runnerDir ("$($spec.Name)_ensemble.stderr.log")

    $backboneEnsembleArgs = @(
        "-m", "src.cli", "ensemble",
        "--config", $spec.TrainConfig,
        "--inputs"
    ) + $ensembleInputs + @(
        "--out", $backboneSubmission,
        "--out-probs", $backboneProbs
    ) + @(
        "data.image_height=$ImageHeight",
        "data.image_width=$ImageWidth",
        "data.val_batch_size=$ValBatchSize",
        "data.num_workers=$NumWorkers"
    )
    Invoke-CheckedPython -Arguments $backboneEnsembleArgs -StdOut $backboneStdOut -StdErr $backboneStdErr

    $validateBackboneCode = "from src.utils.submission import validate_submission_csv; validate_submission_csv(r'$backboneSubmission', template_path=r'$TemplatePath'); print('submission ok')"
    Invoke-CheckedPython -Arguments @("-c", $validateBackboneCode) -StdOut (Join-Path $runnerDir ("$($spec.Name)_ensemble_validate.stdout.log")) -StdErr (Join-Path $runnerDir ("$($spec.Name)_ensemble_validate.stderr.log"))
    Write-RunnerLog "Backbone ensemble complete for $($spec.Name): $backboneSubmission"
}

$finalEnsembleDir = Join-Path $RunRoot "ensemble_3backbones"
New-Item -ItemType Directory -Force -Path $finalEnsembleDir | Out-Null
$finalInputs = @(
    (Join-Path $RunRoot "convnextv2\ensemble_5fold\probs.npy"),
    (Join-Path $RunRoot "swin\ensemble_5fold\probs.npy"),
    (Join-Path $RunRoot "segformer\ensemble_5fold\probs.npy")
)

$finalSubmission = Join-Path $finalEnsembleDir "submission.csv"
$finalProbs = Join-Path $finalEnsembleDir "probs.npy"
$finalStdOut = Join-Path $runnerDir "final_ensemble.stdout.log"
$finalStdErr = Join-Path $runnerDir "final_ensemble.stderr.log"

$finalArgs = @(
    "-m", "src.cli", "ensemble",
    "--config", $backbones[0].TrainConfig,
    "--inputs"
) + $finalInputs + @(
    "--out", $finalSubmission,
    "--out-probs", $finalProbs
) + @(
    "data.image_height=$ImageHeight",
    "data.image_width=$ImageWidth",
    "data.val_batch_size=$ValBatchSize",
    "data.num_workers=$NumWorkers"
)
Invoke-CheckedPython -Arguments $finalArgs -StdOut $finalStdOut -StdErr $finalStdErr

$validateFinalCode = "from src.utils.submission import validate_submission_csv; validate_submission_csv(r'$finalSubmission', template_path=r'$TemplatePath'); print('submission ok')"
Invoke-CheckedPython -Arguments @("-c", $validateFinalCode) -StdOut (Join-Path $runnerDir "final_ensemble_validate.stdout.log") -StdErr (Join-Path $runnerDir "final_ensemble_validate.stderr.log")

$summaryCode = @"
import json
from pathlib import Path

root = Path(r'$RunRoot')
summary = {
    'backbones': ['convnextv2', 'swin', 'segformer'],
    'final_submission': str(root / 'ensemble_3backbones' / 'submission.csv'),
    'final_probs': str(root / 'ensemble_3backbones' / 'probs.npy'),
    'per_backbone': {}
}

for name in summary['backbones']:
    backbone_root = root / name
    metrics = []
    for path in sorted((backbone_root / 'oof').glob('fold_*/metrics.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        metrics.append({'fold': path.parent.name, **data})
    summary['per_backbone'][name] = {
        'ensemble_submission': str(backbone_root / 'ensemble_5fold' / 'submission.csv'),
        'ensemble_probs': str(backbone_root / 'ensemble_5fold' / 'probs.npy'),
        'fold_metrics': metrics,
        'mean_macro_f1': sum(x['macro_f1'] for x in metrics) / len(metrics) if metrics else None,
        'mean_accuracy': sum(x['accuracy'] for x in metrics) / len(metrics) if metrics else None,
    }

(root / 'ensemble_3backbones' / 'metrics_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2, ensure_ascii=False))
"@
Invoke-CheckedPython -Arguments @("-c", $summaryCode) -StdOut (Join-Path $runnerDir "summary.stdout.log") -StdErr (Join-Path $runnerDir "summary.stderr.log")

Write-RunnerLog "All three backbones complete. Final ensemble: $finalSubmission"