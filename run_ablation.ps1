param(
    [switch]$IncludeExtra
)

$ErrorActionPreference = "Stop"

$coreRuns = @(
    @{ Name = "shallow_adam";    Args = @("--hidden", "64", "--optimizer", "adam", "--lr", "0.001") }
    @{ Name = "deep_adam";       Args = @("--hidden", "128", "64", "32", "--optimizer", "adam", "--lr", "0.001") }
    @{ Name = "deep_sgd";        Args = @("--hidden", "128", "64", "32", "--optimizer", "sgd", "--lr", "0.001") }
    @{ Name = "deep_momentum";   Args = @("--hidden", "128", "64", "32", "--optimizer", "momentum", "--lr", "0.001") }
    @{ Name = "deep_rmsprop";    Args = @("--hidden", "128", "64", "32", "--optimizer", "rmsprop", "--lr", "0.001") }
    @{ Name = "deep_bn_adam";    Args = @("--hidden", "128", "64", "32", "--batchnorm", "--optimizer", "adam", "--lr", "0.001") }
    @{ Name = "deep_drop_adam";  Args = @("--hidden", "128", "64", "32", "--dropout", "0.2", "--optimizer", "adam", "--lr", "0.001") }
    @{ Name = "deep_l2_adam";    Args = @("--hidden", "128", "64", "32", "--l2", "0.001", "--optimizer", "adam", "--lr", "0.001") }
    @{ Name = "numpy_deep_adam"; Args = @("--hidden", "128", "64", "32", "--batchnorm", "--dropout", "0.2", "--l2", "0.001", "--optimizer", "adam", "--lr", "0.001") }
)

$extraRuns = @(
    @{ Name = "shallow_bn_drop_l2_adam"; Args = @("--hidden", "64", "--batchnorm", "--dropout", "0.2", "--l2", "0.001", "--optimizer", "adam", "--lr", "0.001") }
    @{ Name = "deep_bn_drop_adam";       Args = @("--hidden", "128", "64", "32", "--batchnorm", "--dropout", "0.2", "--optimizer", "adam", "--lr", "0.001") }
    @{ Name = "deep_bn_l2_adam";         Args = @("--hidden", "128", "64", "32", "--batchnorm", "--l2", "0.001", "--optimizer", "adam", "--lr", "0.001") }
    @{ Name = "deep_drop_l2_adam";       Args = @("--hidden", "128", "64", "32", "--dropout", "0.2", "--l2", "0.001", "--optimizer", "adam", "--lr", "0.001") }
    @{ Name = "deep_sgd_lr1e-2";         Args = @("--hidden", "128", "64", "32", "--optimizer", "sgd", "--lr", "0.01") }
    @{ Name = "deep_momentum_lr1e-2";    Args = @("--hidden", "128", "64", "32", "--optimizer", "momentum", "--lr", "0.01") }
)

$allRuns = if ($IncludeExtra) { $coreRuns + $extraRuns } else { $coreRuns }

foreach ($r in $allRuns) {
    $outDir = "midterm_scratch/outputs/$($r.Name)"
    Write-Host "`n=== [$($r.Name)] ===" -ForegroundColor Cyan
    $cliArgs = @(
        "-m", "midterm_scratch.src.train_cli",
        "--data-dir", "data/cnn_train_val_851",
        "--epochs", "50",
        "--output", $outDir
    ) + $r.Args

    python @cliArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Thí nghiệm $($r.Name) lỗi (exit code $LASTEXITCODE)"
    }
}

Write-Host "`nHoàn tất $($allRuns.Count) thí nghiệm!" -ForegroundColor Green
Get-ChildItem -Path "midterm_scratch\outputs" -Recurse -Include "results.json", "weights.npz" |
    Select-Object FullName, @{ Name = "KB"; Expression = { [math]::Round($_.Length / 1KB, 1) } }
