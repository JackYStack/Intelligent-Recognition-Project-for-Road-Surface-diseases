param(
    [string]$RunRoot = "F:\road_grid_runs\best_multibackbone_fpn_320x560",
    [string]$ConvnextRunRoot = "F:\road_grid_runs\optimization_ablation\e2_convnextv2_grid_fpn_weighted_320x560",
    [string]$PseudoConvnextRunRoot = "F:\road_grid_runs\pseudo_convnext_fpn_320x560",
    [int[]]$Folds = @(0, 1, 2, 3, 4),
    [string]$Python = ".\.venv\Scripts\python.exe",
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
foreach ($fold in $Folds) {
    if ($fold -lt 0 -or $fold -ge 5) {
        throw "Invalid fold id: $fold. Expected fold ids in 0..4."
    }
}

$env:HF_HOME = "F:\hf-cache-road-grid"
$env:TORCH_HOME = "F:\torch-cache-road-grid"
$tmpRoot = "F:\road-grid-tmp"
New-Item -ItemType Directory -Force -Path $tmpRoot | Out-Null
$env:TEMP = $tmpRoot
$env:TMP = $tmpRoot
$env:TMPDIR = $tmpRoot
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:ALBUMENTATIONS_DISABLE_VERSION_CHECK = "1"

$runnerDir = Join-Path $RunRoot "runner"
New-Item -ItemType Directory -Force -Path $runnerDir | Out-Null
$masterLog = Join-Path $runnerDir "master.log"

$specs = @(
    [PSCustomObject]@{
        Name = "swin_fpn"
        TrainConfig = "configs\train_grid_swin_fpn_320x560.yaml"
        ModelType = "grid_fpn"
        Backbone = "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k"
    },
    [PSCustomObject]@{
        Name = "segformer"
        TrainConfig = "configs\train_segformer.yaml"
        ModelType = "segformer"
        Backbone = "pvt_v2_b4"
    }
)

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

function Test-EpochCheckpoint {
    param(
        [string]$ModelRunRoot,
        [int]$Fold
    )
    $ckptDir = Join-Path $ModelRunRoot ("checkpoints\fold_{0}" -f $Fold)
    return (Test-Path $ckptDir) -and [bool](Get-ChildItem $ckptDir -Filter "epoch=*.ckpt" -ErrorAction SilentlyContinue)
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
        "output_dir=$($ModelRunRoot.Replace('\', '/'))",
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
        "train.enable_progress_bar=false",
        "train.save_top_k=1",
        "train.save_last=false"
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
        "model.pretrained=false",
        "infer.tta_hflip=true",
        "infer.tta_sizes=[[320,560],[384,672],[448,784]]"
    )
}

function Get-PrimaryConvnextRunRoot {
    if (Test-Path (Join-Path $PseudoConvnextRunRoot "ensemble_5fold\probs.npy")) {
        return $PseudoConvnextRunRoot
    }
    return $ConvnextRunRoot
}

function Get-ConvnextPhaseProbs {
    $primaryRoot = Get-PrimaryConvnextRunRoot
    $tta448 = Join-Path $primaryRoot "ensemble_5fold_tta448\probs.npy"
    if (Test-Path $tta448) {
        return $tta448
    }
    return Join-Path $primaryRoot "ensemble_5fold\probs.npy"
}

Write-RunnerLog "Starting best multi-backbone run. RunRoot=$RunRoot ConvnextRunRoot=$ConvnextRunRoot"

foreach ($spec in $specs) {
    $modelRunRoot = Join-Path $RunRoot $spec.Name
    New-Item -ItemType Directory -Force -Path $modelRunRoot | Out-Null
    $trainOverrides = Get-TrainOverrides -ModelRunRoot $modelRunRoot -Spec $spec
    $inferOverrides = Get-InferOverrides -Spec $spec

    Write-RunnerLog "=== Backbone $($spec.Name) ==="
    foreach ($fold in $Folds) {
        if (-not (Test-FoldMetrics -ModelRunRoot $modelRunRoot -Fold $fold)) {
            if (Test-EpochCheckpoint -ModelRunRoot $modelRunRoot -Fold $fold) {
                $existingBest = Get-BestCheckpoint -ModelRunRoot $modelRunRoot -Fold $fold
                Write-RunnerLog "OOF missing but checkpoint exists for $($spec.Name) fold $fold. Validating checkpoint: $existingBest"
                Invoke-CheckedPython `
                    -Arguments (@("-m", "src.cli", "validate", "--config", $spec.TrainConfig, "--ckpt", $existingBest, "--fold", [string]$fold) + $trainOverrides) `
                    -StdOut (Join-Path $runnerDir ("{0}_fold_{1}_validate.stdout.log" -f $spec.Name, $fold)) `
                    -StdErr (Join-Path $runnerDir ("{0}_fold_{1}_validate.stderr.log" -f $spec.Name, $fold))
            } else {
                Write-RunnerLog "Training $($spec.Name) fold $fold"
                Invoke-CheckedPython `
                    -Arguments (@("-m", "src.cli", "train", "--config", $spec.TrainConfig, "--fold", [string]$fold) + $trainOverrides) `
                    -StdOut (Join-Path $runnerDir ("{0}_fold_{1}_train.stdout.log" -f $spec.Name, $fold)) `
                    -StdErr (Join-Path $runnerDir ("{0}_fold_{1}_train.stderr.log" -f $spec.Name, $fold))
            }
        } else {
            Write-RunnerLog "$($spec.Name) fold $fold OOF exists. Skipping training."
        }

        $bestCkpt = Get-BestCheckpoint -ModelRunRoot $modelRunRoot -Fold $fold
        Write-RunnerLog "Best checkpoint for $($spec.Name) fold ${fold}: $bestCkpt"
        $inferDir = Join-Path $modelRunRoot ("infer_phase_a_fold{0}" -f $fold)
        New-Item -ItemType Directory -Force -Path $inferDir | Out-Null
        $submission = Join-Path $inferDir "submission.csv"
        $probs = Join-Path $inferDir "probs.npy"
        if (-not (Test-FoldInference -ModelRunRoot $modelRunRoot -Fold $fold)) {
            Invoke-CheckedPython `
                -Arguments (@("-m", "src.cli", "infer", "--config", $spec.TrainConfig, "--ckpt", $bestCkpt, "--out", $submission) + $inferOverrides + @("infer.probs_path=$($probs.Replace('\', '/'))")) `
                -StdOut (Join-Path $runnerDir ("{0}_fold_{1}_infer.stdout.log" -f $spec.Name, $fold)) `
                -StdErr (Join-Path $runnerDir ("{0}_fold_{1}_infer.stderr.log" -f $spec.Name, $fold))
        } else {
            Write-RunnerLog "$($spec.Name) fold $fold inference exists. Skipping inference."
        }

        $validateCode = "from src.utils.submission import validate_submission_csv; validate_submission_csv(r'$submission', template_path=r'$TemplatePath'); print('submission ok')"
        Invoke-CheckedPython `
            -Arguments @("-c", $validateCode) `
            -StdOut (Join-Path $runnerDir ("{0}_fold_{1}_submission_validate.stdout.log" -f $spec.Name, $fold)) `
            -StdErr (Join-Path $runnerDir ("{0}_fold_{1}_submission_validate.stderr.log" -f $spec.Name, $fold))
    }

    $ensembleDir = Join-Path $modelRunRoot "ensemble_5fold"
    New-Item -ItemType Directory -Force -Path $ensembleDir | Out-Null
    $ensembleInputs = foreach ($fold in $Folds) { Join-Path $modelRunRoot ("infer_phase_a_fold{0}\probs.npy" -f $fold) }
    Invoke-CheckedPython `
        -Arguments (@("-m", "src.cli", "ensemble", "--config", $spec.TrainConfig, "--inputs") + $ensembleInputs + @("--out", (Join-Path $ensembleDir "submission.csv"), "--out-probs", (Join-Path $ensembleDir "probs.npy")) + $inferOverrides) `
        -StdOut (Join-Path $runnerDir ("{0}_ensemble.stdout.log" -f $spec.Name)) `
        -StdErr (Join-Path $runnerDir ("{0}_ensemble.stderr.log" -f $spec.Name))
}

$finalDir = Join-Path $RunRoot "ensemble_convnext_swin_segformer"
New-Item -ItemType Directory -Force -Path $finalDir | Out-Null
$finalSubmission = Join-Path $finalDir "submission.csv"
$finalProbs = Join-Path $finalDir "probs.npy"
$convnextPhaseProbs = Get-ConvnextPhaseProbs
$primaryConvnextRunRoot = Get-PrimaryConvnextRunRoot
Write-RunnerLog "Final ensemble will use ConvNeXt root: $primaryConvnextRunRoot"
$finalInputs = @(
    $convnextPhaseProbs,
    (Join-Path $RunRoot "swin_fpn\ensemble_5fold\probs.npy"),
    (Join-Path $RunRoot "segformer\ensemble_5fold\probs.npy")
)
$oofGroups = @(
    (($Folds | ForEach-Object { Join-Path $primaryConvnextRunRoot ("oof\fold_{0}\oof_probs.npy" -f $_) }) -join ","),
    (($Folds | ForEach-Object { Join-Path $RunRoot ("swin_fpn\oof\fold_{0}\oof_probs.npy" -f $_) }) -join ","),
    (($Folds | ForEach-Object { Join-Path $RunRoot ("segformer\oof\fold_{0}\oof_probs.npy" -f $_) }) -join ",")
)
$oofTargets = $Folds | ForEach-Object { Join-Path $primaryConvnextRunRoot ("oof\fold_{0}\oof_targets.npy" -f $_) }
Invoke-CheckedPython `
    -Arguments (@("-m", "src.cli", "ensemble", "--config", "configs\train_grid_convnextv2_fpn_320x560.yaml", "--inputs") + $finalInputs + @("--oof-input-groups") + $oofGroups + @("--oof-targets") + $oofTargets + @("--weight-step", "0.01", "--out", $finalSubmission, "--out-probs", $finalProbs)) `
    -StdOut (Join-Path $runnerDir "final_ensemble.stdout.log") `
    -StdErr (Join-Path $runnerDir "final_ensemble.stderr.log")

$makeOofCode = @"
import json
from pathlib import Path
import numpy as np

root = Path(r'$RunRoot')
conv = Path(r'$primaryConvnextRunRoot')
weights_path = root / 'ensemble_convnext_swin_segformer' / 'submission.weights.json'
weights = np.asarray(json.loads(weights_path.read_text(encoding='utf-8'))['weights'], dtype=np.float32)
groups = [
    [conv / 'oof' / f'fold_{i}' / 'oof_probs.npy' for i in range(5)],
    [root / 'swin_fpn' / 'oof' / f'fold_{i}' / 'oof_probs.npy' for i in range(5)],
    [root / 'segformer' / 'oof' / f'fold_{i}' / 'oof_probs.npy' for i in range(5)],
]
arrays = [np.concatenate([np.load(p).astype(np.float32) for p in group], axis=0) for group in groups]
probs = np.zeros_like(arrays[0], dtype=np.float32)
for w, arr in zip(weights, arrays):
    probs += float(w) * arr
out = root / 'ensemble_convnext_swin_segformer' / 'oof_ensemble_probs.npy'
np.save(out, probs)
print(out)
"@
Invoke-CheckedPython `
    -Arguments @("-c", $makeOofCode) `
    -StdOut (Join-Path $runnerDir "make_oof_ensemble.stdout.log") `
    -StdErr (Join-Path $runnerDir "make_oof_ensemble.stderr.log")

$calDir = Join-Path $finalDir "calibration"
New-Item -ItemType Directory -Force -Path $calDir | Out-Null
Invoke-CheckedPython `
    -Arguments (@("-m", "src.cli", "calibrate", "--config", "configs\train_grid_convnextv2_fpn_320x560.yaml", "--oof-probs", (Join-Path $finalDir "oof_ensemble_probs.npy"), "--oof-targets") + $oofTargets + @("--phase-probs", $finalProbs, "--out-dir", $calDir, "--out", (Join-Path $calDir "submission_calibrated.csv"), "--out-probs", (Join-Path $calDir "probs_calibrated.npy"))) `
    -StdOut (Join-Path $runnerDir "final_calibration.stdout.log") `
    -StdErr (Join-Path $runnerDir "final_calibration.stderr.log")

$validateFinalCode = "from src.utils.submission import validate_submission_csv; t=r'$TemplatePath'; validate_submission_csv(r'$finalSubmission', template_path=t); validate_submission_csv(r'$(Join-Path $calDir 'submission_calibrated.csv')', template_path=t); print('final submissions ok')"
Invoke-CheckedPython `
    -Arguments @("-c", $validateFinalCode) `
    -StdOut (Join-Path $runnerDir "final_submission_validate.stdout.log") `
    -StdErr (Join-Path $runnerDir "final_submission_validate.stderr.log")

Write-RunnerLog "Best multi-backbone run complete. Final calibrated submission: $(Join-Path $calDir 'submission_calibrated.csv')"
