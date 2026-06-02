param(
    [string]$RunRoot = "F:\road_grid_runs\pseudo_convnext_fpn_320x560",
    [string]$ConvnextBaseRunRoot = "F:\road_grid_runs\optimization_ablation\e2_convnextv2_grid_fpn_weighted_320x560",
    [string]$BestMultiRoot = "F:\road_grid_runs\best_multibackbone_fpn_320x560",
    [int[]]$Folds = @(0, 1, 2, 3, 4),
    [string]$Python = ".\.venv\Scripts\python.exe",
    [string]$TrainConfig = "configs\train_grid_convnextv2_fpn_320x560.yaml",
    [string]$TemplatePath = "..\Dataset\competition_public_phase_a_20260414\submission_templates\phase_a_submission_template.csv",
    [int]$ImageHeight = 320,
    [int]$ImageWidth = 560,
    [int]$BatchSize = 1,
    [int]$ValBatchSize = 1,
    [int]$NumWorkers = 2,
    [int]$TrainMaxEpochs = 4,
    [double]$LearningRate = 0.00005,
    [double]$PseudoLossWeight = 0.2
)

$ErrorActionPreference = "Continue"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $ProjectRoot

$env:HF_HOME = "F:\hf-cache-road-grid"
$env:TORCH_HOME = "F:\torch-cache-road-grid"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

$runnerDir = Join-Path $RunRoot "runner"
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
    param([int]$Fold)
    return Test-Path (Join-Path $RunRoot ("oof\fold_{0}\metrics.json" -f $Fold))
}

function Test-FoldInference {
    param([int]$Fold)
    return (Test-Path (Join-Path $RunRoot ("infer_phase_a_fold{0}\submission.csv" -f $Fold))) -and
        (Test-Path (Join-Path $RunRoot ("infer_phase_a_fold{0}\probs.npy" -f $Fold)))
}

function Ensure-PseudoLabels {
    $pseudoDir = Join-Path $ConvnextBaseRunRoot "pseudo_phase_a_calibrated"
    $labels = Join-Path $pseudoDir "pseudo_labels.npy"
    $mask = Join-Path $pseudoDir "pseudo_mask.npy"
    $probs = Join-Path $pseudoDir "pseudo_probs.npy"
    $names = Join-Path $pseudoDir "pseudo.names.txt"
    if ((Test-Path $labels) -and (Test-Path $mask) -and (Test-Path $probs) -and (Test-Path $names)) {
        return [PSCustomObject]@{ Labels = $labels; Mask = $mask; Probs = $probs; Names = $names }
    }
    $sourceProbs = Join-Path $ConvnextBaseRunRoot "calibration_5fold\probs_calibrated.npy"
    $votes = foreach ($fold in $Folds) { Join-Path $ConvnextBaseRunRoot ("infer_phase_a_fold{0}\probs.npy" -f $fold) }
    Invoke-CheckedPython `
        -Arguments (@("-m", "src.cli", "pseudo", "--config", $TrainConfig, "--probs", $sourceProbs, "--vote-probs") + $votes + @("--out-dir", $pseudoDir)) `
        -StdOut (Join-Path $runnerDir "make_pseudo.stdout.log") `
        -StdErr (Join-Path $runnerDir "make_pseudo.stderr.log")
    return [PSCustomObject]@{ Labels = $labels; Mask = $mask; Probs = $probs; Names = $names }
}

$pseudo = Ensure-PseudoLabels
$commonTrainOverrides = @(
    "output_dir=$($RunRoot.Replace('\', '/'))",
    "data.image_height=$ImageHeight",
    "data.image_width=$ImageWidth",
    "data.batch_size=$BatchSize",
    "data.val_batch_size=$ValBatchSize",
    "data.num_workers=$NumWorkers",
    "model.pretrained=false",
    "train.max_epochs=$TrainMaxEpochs",
    "train.lr=$LearningRate",
    "train.min_lr=0.000001",
    "train.accelerator=gpu",
    "train.devices=1",
    "train.strategy=auto",
    "train.deterministic=false",
    "train.enable_progress_bar=false",
    "train.early_stopping_patience=3",
    "pseudo.enabled=true",
    "pseudo.image_dir=../Dataset/competition_public_phase_a_20260414/test_phase1/images",
    "pseudo.labels_path=$($pseudo.Labels.Replace('\', '/'))",
    "pseudo.mask_path=$($pseudo.Mask.Replace('\', '/'))",
    "pseudo.probs_path=$($pseudo.Probs.Replace('\', '/'))",
    "pseudo.names_path=$($pseudo.Names.Replace('\', '/'))",
    "pseudo.loss_weight=$PseudoLossWeight",
    "pseudo.sampler_weight=0.15"
)

$commonInferOverrides = @(
    "data.image_height=$ImageHeight",
    "data.image_width=$ImageWidth",
    "data.val_batch_size=$ValBatchSize",
    "data.num_workers=$NumWorkers",
    "model.pretrained=false",
    "infer.tta_hflip=true",
    "infer.tta_sizes=[[320,560],[384,672],[448,784]]"
)

Write-RunnerLog "Starting ConvNeXtV2 pseudo fine-tune. RunRoot=$RunRoot Base=$ConvnextBaseRunRoot"

foreach ($fold in $Folds) {
    $baseCkpt = Get-BestCheckpoint -ModelRunRoot $ConvnextBaseRunRoot -Fold $fold
    if (-not (Test-FoldMetrics -Fold $fold)) {
        Write-RunnerLog "Pseudo fine-tuning fold $fold from $baseCkpt"
        Invoke-CheckedPython `
            -Arguments (@("-m", "src.cli", "train", "--config", $TrainConfig, "--fold", [string]$fold, "--init-ckpt", $baseCkpt) + $commonTrainOverrides) `
            -StdOut (Join-Path $runnerDir ("fold_{0}_train.stdout.log" -f $fold)) `
            -StdErr (Join-Path $runnerDir ("fold_{0}_train.stderr.log" -f $fold))
    } else {
        Write-RunnerLog "Fold $fold pseudo OOF exists. Skipping fine-tune."
    }

    $bestCkpt = Get-BestCheckpoint -ModelRunRoot $RunRoot -Fold $fold
    Write-RunnerLog "Best pseudo checkpoint for fold ${fold}: $bestCkpt"
    $inferDir = Join-Path $RunRoot ("infer_phase_a_fold{0}" -f $fold)
    New-Item -ItemType Directory -Force -Path $inferDir | Out-Null
    $submission = Join-Path $inferDir "submission.csv"
    $probs = Join-Path $inferDir "probs.npy"
    if (-not (Test-FoldInference -Fold $fold)) {
        Invoke-CheckedPython `
            -Arguments (@("-m", "src.cli", "infer", "--config", $TrainConfig, "--ckpt", $bestCkpt, "--out", $submission) + $commonInferOverrides + @("infer.probs_path=$($probs.Replace('\', '/'))")) `
            -StdOut (Join-Path $runnerDir ("fold_{0}_infer.stdout.log" -f $fold)) `
            -StdErr (Join-Path $runnerDir ("fold_{0}_infer.stderr.log" -f $fold))
    }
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

$calDir = Join-Path $RunRoot "calibration_5fold"
New-Item -ItemType Directory -Force -Path $calDir | Out-Null
$oofProbs = foreach ($fold in $Folds) { Join-Path $RunRoot ("oof\fold_{0}\oof_probs.npy" -f $fold) }
$oofTargets = foreach ($fold in $Folds) { Join-Path $RunRoot ("oof\fold_{0}\oof_targets.npy" -f $fold) }
Invoke-CheckedPython `
    -Arguments (@("-m", "src.cli", "calibrate", "--config", $TrainConfig, "--oof-probs") + $oofProbs + @("--oof-targets") + $oofTargets + @("--phase-probs", $ensembleProbs, "--out-dir", $calDir, "--out", (Join-Path $calDir "submission_calibrated.csv"), "--out-probs", (Join-Path $calDir "probs_calibrated.npy")) + $commonInferOverrides) `
    -StdOut (Join-Path $runnerDir "calibration.stdout.log") `
    -StdErr (Join-Path $runnerDir "calibration.stderr.log")

if ((Test-Path (Join-Path $BestMultiRoot "swin_fpn\ensemble_5fold\probs.npy")) -and (Test-Path (Join-Path $BestMultiRoot "segformer\ensemble_5fold\probs.npy"))) {
    $finalDir = Join-Path $RunRoot "final_with_swin_segformer"
    New-Item -ItemType Directory -Force -Path $finalDir | Out-Null
    $finalInputs = @(
        $ensembleProbs,
        (Join-Path $BestMultiRoot "swin_fpn\ensemble_5fold\probs.npy"),
        (Join-Path $BestMultiRoot "segformer\ensemble_5fold\probs.npy")
    )
    $oofGroups = @(
        (($Folds | ForEach-Object { Join-Path $RunRoot ("oof\fold_{0}\oof_probs.npy" -f $_) }) -join ","),
        (($Folds | ForEach-Object { Join-Path $BestMultiRoot ("swin_fpn\oof\fold_{0}\oof_probs.npy" -f $_) }) -join ","),
        (($Folds | ForEach-Object { Join-Path $BestMultiRoot ("segformer\oof\fold_{0}\oof_probs.npy" -f $_) }) -join ",")
    )
    $finalSubmission = Join-Path $finalDir "submission.csv"
    $finalProbs = Join-Path $finalDir "probs.npy"
    Invoke-CheckedPython `
        -Arguments (@("-m", "src.cli", "ensemble", "--config", $TrainConfig, "--inputs") + $finalInputs + @("--oof-input-groups") + $oofGroups + @("--oof-targets") + $oofTargets + @("--weight-step", "0.05", "--out", $finalSubmission, "--out-probs", $finalProbs)) `
        -StdOut (Join-Path $runnerDir "final_ensemble.stdout.log") `
        -StdErr (Join-Path $runnerDir "final_ensemble.stderr.log")
}

$validateCode = "from src.utils.submission import validate_submission_csv; t=r'$TemplatePath'; validate_submission_csv(r'$ensembleSubmission', template_path=t); validate_submission_csv(r'$(Join-Path $calDir 'submission_calibrated.csv')', template_path=t); print('pseudo submissions ok')"
Invoke-CheckedPython `
    -Arguments @("-c", $validateCode) `
    -StdOut (Join-Path $runnerDir "submission_validate.stdout.log") `
    -StdErr (Join-Path $runnerDir "submission_validate.stderr.log")

Write-RunnerLog "Pseudo fine-tune run complete. Calibrated submission: $(Join-Path $calDir 'submission_calibrated.csv')"
