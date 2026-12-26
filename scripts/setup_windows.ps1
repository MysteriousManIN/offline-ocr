# PowerShell setup (run from project root):
# powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 -Profile lite
param(
    [ValidateSet("t4", "lite")][string]$Profile = "lite",
    [ValidateSet("auto", "cuda", "cpu")][string]$Backend = "auto"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root

py -3.12 -m venv .venv
if ($LASTEXITCODE) { throw "Install Python 3.12 first: winget install Python.Python.3.12" }
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\pip install -r requirements.txt
if ($LASTEXITCODE) { throw "pip install failed" }

# Install llama-server locally under src\runtime\bin\llama\
$LlamaDir = Join-Path $Root "src\runtime\bin\llama"
$LlamaExe = Join-Path $LlamaDir "llama-server.exe"
$UseCpu = $false
if ($Backend -eq "cpu") {
    $UseCpu = $true
} elseif ($Backend -eq "auto") {
    $UseCpu = -not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
}

if (-not (Test-Path $LlamaExe)) {
    New-Item -ItemType Directory -Force -Path $LlamaDir | Out-Null
    Write-Host "Downloading latest llama-server release into src\runtime\bin\llama\ ..."
    $Releases = Invoke-RestMethod "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
    $ToDownload = @()
    foreach ($Release in $Releases) {
        $Assets = $Release.assets
        if (-not $UseCpu) {
            $BinAsset = $Assets | Where-Object { $_.name -match "^llama-.*-bin-win-cuda-12\..*-x64\.zip$" } | Select-Object -First 1
            if (-not $BinAsset) {
                $BinAsset = $Assets | Where-Object { $_.name -match "^llama-.*-bin-win-cuda-.*-x64\.zip$" } | Select-Object -First 1
            }
            $CudaVer = if ($BinAsset -and $BinAsset.name -match "cuda-(\d+\.\d+)") { $Matches[1] } else { "" }
            $CudartAsset = $Assets | Where-Object { $_.name -match "^cudart-llama-bin-win-cuda-$([regex]::Escape($CudaVer))-x64\.zip$" } | Select-Object -First 1
            $ToDownload = @($BinAsset, $CudartAsset) | Where-Object { $_ -ne $null }
        } else {
            $BinAsset = $Assets | Where-Object { $_.name -match "^llama-.*-bin-win-cpu-x64\.zip$" } | Select-Object -First 1
            $ToDownload = @($BinAsset) | Where-Object { $_ -ne $null }
        }
        if ($ToDownload.Count -gt 0) { break }
    }
    if (-not $ToDownload) { throw "Could not find llama.cpp release archive; extract binaries manually into src\runtime\bin\llama\." }
    foreach ($Asset in $ToDownload) {
        $ZipPath = Join-Path $env:TEMP $Asset.name
        Invoke-WebRequest -Uri $Asset.browser_download_url -OutFile $ZipPath
        Expand-Archive -Path $ZipPath -DestinationPath $LlamaDir -Force
        Remove-Item $ZipPath -Force
    }
}

if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    if ($UseCpu) {
        (Get-Content .env) -replace "^GPU_LAYERS=.*", "GPU_LAYERS=0" | Set-Content .env
    }
}

.\.venv\Scripts\python download_models.py --profile $Profile
if ($LASTEXITCODE) { throw "Model download failed" }
Write-Host "Ready! Run: .\.venv\Scripts\python main.py"
