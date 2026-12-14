$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$runsDir = Join-Path $root "evals\runs"
$log = Join-Path $runsDir "local_run.log"
$python = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"

$allModels = @(
    @{ Name = "qwen3.5:4b-q8_0"; Config = "config/qwen3.5-4b-local.env"; Tag = "local-qwen35-4b-q8-v2" },
    @{ Name = "qwen3.5:9b-q8_0"; Config = "config/qwen3.5-9b-local.env"; Tag = "local-qwen35-9b-q8-v2" },
    @{ Name = "qwen2.5:7b-instruct-q8_0"; Config = "config/qwen2.5-7b-local.env"; Tag = "local-qwen25-7b-q8" }
)
$probeCases = "s-claim-deadline,c-theft-keys"

function Log($text) {
    $line = "$(Get-Date -Format s) $text"
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding UTF8
}

function Fail($text) {
    Log "FAILED: $text"
    Read-Host "Press Enter to close"
    exit 1
}

function Find-Ollama {
    $cmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $path = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
    if (Test-Path $path) { return $path }
    return $null
}

function Wait-Server {
    for ($i = 0; $i -lt 60; $i++) {
        try {
            Invoke-RestMethod "http://localhost:11434/api/version" -ErrorAction Stop | Out-Null
            return $true
        } catch {
            Start-Sleep 2
        }
    }
    return $false
}

function Run-Eval($tag, $config, $extra) {
    $arguments = @("-m", "evals.run", "--strategy", "corpus_agent", "--model", $config, "--tag", $tag, "--workers", "1") + $extra
    $process = Start-Process $python -ArgumentList $arguments -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput (Join-Path $runsDir "$tag.out.log") `
        -RedirectStandardError (Join-Path $runsDir "$tag.err.log")
    return $process.ExitCode
}

function Last-Run($tag) {
    return Get-ChildItem $runsDir -Directory -Filter "*_$tag" | Sort-Object Name | Select-Object -Last 1
}

function Is-Finished($tag) {
    $dir = Last-Run $tag
    return $dir -and (Test-Path (Join-Path $dir.FullName "summary.json"))
}

function Count-Errors($tag) {
    $dir = Last-Run $tag
    if (-not $dir) { return -1 }
    $results = Join-Path $dir.FullName "results.jsonl"
    if (-not (Test-Path $results)) { return -1 }
    $rows = Get-Content $results -Encoding UTF8 | ForEach-Object { $_ | ConvertFrom-Json }
    return @($rows | Where-Object { $_.error }).Count
}

Log "start"
$models = @($allModels | Where-Object { -not (Is-Finished $_.Tag) })
if ($models.Count -eq 0) { Log "all models are already evaluated"; Read-Host "Press Enter to close"; exit 0 }
Log "to evaluate: $(($models | ForEach-Object { $_.Name }) -join ', ')"

$ollama = Find-Ollama
if (-not $ollama) {
    Log "installing Ollama via winget"
    winget install --id Ollama.Ollama -e --silent --accept-source-agreements --accept-package-agreements
    $ollama = Find-Ollama
    if (-not $ollama) { Fail "Ollama is not installed (winget exit code $LASTEXITCODE)" }
}
Log "ollama: $ollama"

[Environment]::SetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", "65536", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_NUM_PARALLEL", "1", "User")
$env:OLLAMA_CONTEXT_LENGTH = "65536"
$env:OLLAMA_NUM_PARALLEL = "1"

Get-Process "ollama app", "ollama" -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep 2
Start-Process $ollama -ArgumentList "serve" -NoNewWindow `
    -RedirectStandardOutput (Join-Path $runsDir "ollama_serve.out.log") `
    -RedirectStandardError (Join-Path $runsDir "ollama_serve.log")
if (-not (Wait-Server)) { Fail "Ollama server did not start, see evals\runs\ollama_serve.log" }
Log "server is up"

foreach ($model in $models) {
    $pulled = $false
    for ($attempt = 1; $attempt -le 3 -and -not $pulled; $attempt++) {
        Log "pull $($model.Name), attempt $attempt"
        & $ollama pull $model.Name
        $pulled = $LASTEXITCODE -eq 0
    }
    if (-not $pulled) { Fail "pull $($model.Name)" }
}

$list = & $ollama list | Out-String
Log "models:`n$list"
foreach ($model in $models) {
    if ($list -notmatch [regex]::Escape($model.Name)) { Fail "model is missing after pull: $($model.Name)" }
}

foreach ($model in $models) {
    $tag = "$($model.Tag)-probe"
    Log "probe $($model.Name)"
    $code = Run-Eval $tag $model.Config @("--case", $probeCases)
    $errors = Count-Errors $tag
    Log "probe $($model.Name): exit $code, errors $errors"
    if ($code -ne 0 -or $errors -ne 0) { Fail "probe $($model.Name), see evals\runs\$tag.out.log and $tag.err.log" }
}

foreach ($model in $models) {
    Log "full run $($model.Name)"
    $code = Run-Eval $model.Tag $model.Config @("--repeats", "1")
    Log "full run $($model.Name): exit $code, errors $(Count-Errors $model.Tag)"
}

& $python -m evals.report
Log "done"
Read-Host "Press Enter to close"
