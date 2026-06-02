param(
    [string]$RunRoot = "F:\road_grid_runs\optimization_ablation",
    [string]$BaselineRunRoot = "F:\road_grid_runs\convnextv2_fold0_gpu_10epoch_224x392",
    [int]$Fold = 0,
    [string]$Python = ".\.venv\Scripts\python.exe",
    [switch]$SkipCalibration,
    [switch]$SkipTraining
)

$ErrorActionPreference = "Continue"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $ProjectRoot

$env:HF_HOME = "F:\hf-cache-road-grid"
$env:TORCH_HOME = "F:\torch-cache-road-grid"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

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

function Invoke-TrainFold {
    param(
        [string]$Config,
        [string]$OutputDir,
        [int]$Height,
        [int]$Width,
        [string]$Name
    )
    $stdout = Join-Path $runnerDir "$Name.train.stdout.log"
    $stderr = Join-Path $runnerDir "$Name.train.stderr.log"
    $overrides = @(
        "output_dir=$($OutputDir.Replace('\', '/'))",
        "data.image_height=$Height",
        "data.image_width=$Width",
        "data.batch_size=1",
        "data.val_batch_size=1",
        "data.num_workers=0",
        "train.accelerator=gpu",
        "train.devices=1",
        "train.strategy=auto",
        "train.deterministic=false",
        "train.enable_progress_bar=false"
    )
    Invoke-CheckedPython -Arguments (@("-m", "src.cli", "train", "--config", $Config, "--fold", [string]$Fold) + $overrides) -StdOut $stdout -StdErr $stderr
}

Write-RunnerLog "Starting optimization ablation. RunRoot=$RunRoot Fold=$Fold"

if (-not $SkipCalibration) {
    $calibrationDir = Join-Path $RunRoot "e0_calibration"
    New-Item -ItemType Directory -Force -Path $calibrationDir | Out-Null
    $oofProbs = foreach ($i in 0..4) { Join-Path $BaselineRunRoot ("oof\fold_{0}\oof_probs.npy" -f $i) }
    $oofTargets = foreach ($i in 0..4) { Join-Path $BaselineRunRoot ("oof\fold_{0}\oof_targets.npy" -f $i) }
    $phaseProbs = Join-Path $BaselineRunRoot "ensemble_5fold\probs.npy"
    $submission = Join-Path $calibrationDir "submission_calibrated.csv"
    $calibratedProbs = Join-Path $calibrationDir "probs_calibrated.npy"
    Invoke-CheckedPython -Arguments (@(
        "-m", "src.cli", "calibrate",
        "--config", "configs\infer.yaml",
        "--oof-probs"
    ) + $oofProbs + @(
        "--oof-targets"
    ) + $oofTargets + @(
        "--phase-probs", $phaseProbs,
        "--out-dir", $calibrationDir,
        "--out", $submission,
        "--out-probs", $calibratedProbs,
        "data.image_height=224",
        "data.image_width=392",
        "data.val_batch_size=1",
        "data.num_workers=0"
    )) -StdOut (Join-Path $runnerDir "e0_calibration.stdout.log") -StdErr (Join-Path $runnerDir "e0_calibration.stderr.log")
}

if (-not $SkipTraining) {
    Invoke-TrainFold -Config "configs\train_grid_convnextv2.yaml" -OutputDir (Join-Path $RunRoot "e1_convnextv2_grid_weighted_224x392") -Height 224 -Width 392 -Name "e1_convnextv2_grid"
    Invoke-TrainFold -Config "configs\train_grid_convnextv2_fpn_320x560.yaml" -OutputDir (Join-Path $RunRoot "e2_convnextv2_grid_fpn_weighted_320x560") -Height 320 -Width 560 -Name "e2_convnextv2_grid_fpn"
}

Write-RunnerLog "Ablation script complete. Review per-fold metrics.json under $RunRoot before launching all folds."
