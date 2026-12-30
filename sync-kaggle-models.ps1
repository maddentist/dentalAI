<#
.SYNOPSIS
    Syncs the latest trained ONNX models from a Kaggle notebook's outputs into
    DentalAI.train/exports/ and dentalAI.UI/.../wwwroot/models/.

.DESCRIPTION
    Calls the Kaggle REST API directly (no Python or Kaggle CLI required).
    Checks a local version/timestamp stamp so builds with up-to-date models
    complete in milliseconds and offline builds never fail when local models exist.
#>
[CmdletBinding()]
param(
    [string]$UserName = "mathieuderbanne",
    [string]$KernelSlug = "dentalai",
    [int]$CooldownMinutes = 5,
    [switch]$Force,
    [switch]$CheckOnly,
    [switch]$Strict,
    [switch]$Quiet
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

# Ensure TLS 1.2+ on Windows PowerShell 5.1
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$scriptDir    = Split-Path -Parent $MyInvocation.MyCommand.Path
$solutionRoot = Split-Path -Parent $scriptDir
$exportsDir   = Join-Path $scriptDir "exports"
$uiModelsDir  = Join-Path $solutionRoot "dentalAI.UI\com.maddentist.dentalAI.WebUI\wwwroot\models"
$stampPath    = Join-Path $exportsDir ".kaggle-models-sync.json"

$expectedModels = @("teeth_fdi_seg.onnx", "disease_seg.onnx")

function Write-Info([string]$Message) {
    if (-not $Quiet) {
        Write-Host "[KaggleSync] $Message"
    }
}

function Write-Warn([string]$Message) {
    Write-Warning "[KaggleSync] $Message"
}

function Test-LocalModelsPresent {
    foreach ($name in $expectedModels) {
        if (-not (Test-Path (Join-Path $uiModelsDir $name))) {
            return $false
        }
    }
    return $true
}

function Load-Stamp {
    if (-not (Test-Path $stampPath)) { return $null }
    try {
        return Get-Content -LiteralPath $stampPath -Raw | ConvertFrom-Json
    } catch {
        return $null
    }
}

function Save-Stamp($StampObj) {
    New-Item -ItemType Directory -Force -Path $exportsDir | Out-Null
    $StampObj | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $stampPath -Encoding UTF8
}

function Get-KaggleAuthHeaders {
    $candidates = @(
        (Join-Path $solutionRoot "kaggle.json"),
        (Join-Path $env:USERPROFILE ".kaggle\kaggle.json")
    )

    foreach ($path in $candidates) {
        if ($path -and (Test-Path -LiteralPath $path)) {
            $creds = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
            if ($creds.key -and $creds.key.ToString().StartsWith("KGAT_")) {
                return @{
                    Authorization = "Bearer $($creds.key)"
                    Accept        = "application/json"
                }
            }
            if ($creds.username -and $creds.key) {
                $pair = "$($creds.username):$($creds.key)"
                $b64  = [Convert]::ToBase64String([Text.Encoding]::ASCII.GetBytes($pair))
                return @{
                    Authorization = "Basic $b64"
                    Accept        = "application/json"
                }
            }
        }
    }

    if ($env:KAGGLE_API_TOKEN) {
        return @{
            Authorization = "Bearer $env:KAGGLE_API_TOKEN"
            Accept        = "application/json"
        }
    }

    $accessTokenFile = Join-Path $env:USERPROFILE ".kaggle\access_token"
    if (Test-Path -LiteralPath $accessTokenFile) {
        $tok = (Get-Content -LiteralPath $accessTokenFile -Raw).Trim()
        if ($tok) {
            return @{
                Authorization = "Bearer $tok"
                Accept        = "application/json"
            }
        }
    }

    if ($env:KAGGLE_USERNAME -and $env:KAGGLE_KEY) {
        $pair = "$($env:KAGGLE_USERNAME):$($env:KAGGLE_KEY)"
        $b64  = [Convert]::ToBase64String([Text.Encoding]::ASCII.GetBytes($pair))
        return @{
            Authorization = "Basic $b64"
            Accept        = "application/json"
        }
    }

    return $null
}

function Get-AllKernelOutputFiles([hashtable]$Headers) {
    $allFiles = New-Object System.Collections.Generic.List[object]
    $pageToken = $null
    $lastResponse = $null

    do {
        $uri = "https://www.kaggle.com/api/v1/kernels/output?userName=$([Uri]::EscapeDataString($UserName))&kernelSlug=$([Uri]::EscapeDataString($KernelSlug))"
        if ($pageToken) {
            $uri += "&pageToken=$([Uri]::EscapeDataString($pageToken))"
        }

        $resp = Invoke-RestMethod -Uri $uri -Headers $Headers -Method Get -TimeoutSec 20
        $lastResponse = $resp

        if ($resp.files) {
            foreach ($f in $resp.files) {
                $allFiles.Add($f)
            }
        }

        $pageToken = $resp.nextPageToken
    } while ($pageToken)

    return @{
        Files    = $allFiles
        Response = $lastResponse
    }
}

function Get-KernelVersion([hashtable]$Headers) {
    try {
        $uri = "https://www.kaggle.com/api/v1/kernels/pull?userName=$([Uri]::EscapeDataString($UserName))&kernelSlug=$([Uri]::EscapeDataString($KernelSlug))"
        $resp = Invoke-RestMethod -Uri $uri -Headers $Headers -Method Get -TimeoutSec 20
        if ($resp.metadata -and $null -ne $resp.metadata.currentVersionNumber) {
            return [int]$resp.metadata.currentVersionNumber
        }
        if ($resp.metadata -and $null -ne $resp.metadata.versionNumber) {
            return [int]$resp.metadata.versionNumber
        }
    } catch {
        # Version metadata is optional; fall back to per-file url/size fingerprint
    }
    return $null
}

# 1. Fast cooldown check so rapid F5 rebuilds add ~0 ms latency
$stamp = Load-Stamp
$modelsPresent = Test-LocalModelsPresent
$kernelId = "$UserName/$KernelSlug"

if (-not $Force -and -not $CheckOnly -and $modelsPresent -and $stamp -and $stamp.kernel -eq $kernelId -and $stamp.lastCheckedUtc) {
    try {
        $lastChecked = [DateTimeOffset]::Parse($stamp.lastCheckedUtc)
        $ageMinutes = ([DateTimeOffset]::UtcNow - $lastChecked).TotalMinutes
        if ($ageMinutes -lt $CooldownMinutes) {
            Write-Info "Skipping check (checked $([Math]::Round($ageMinutes, 1)) min ago; use -Force to check now)."
            exit 0
        }
    } catch {
        # Ignore malformed timestamp and proceed with check
    }
}

# 2. Load credentials
$headers = Get-KaggleAuthHeaders
if (-not $headers) {
    $msg = "No Kaggle credentials found (expected $solutionRoot\kaggle.json or ~/.kaggle/kaggle.json)."
    if ($modelsPresent -and -not $Strict) {
        Write-Warn "$msg Continuing with existing local models."
        exit 0
    }
    Write-Error $msg
    exit 1
}

# 3. Query Kaggle kernel output files + version
try {
    Write-Info "Checking Kaggle outputs for '$kernelId'..."
    $outputInfo = Get-AllKernelOutputFiles -Headers $headers
    $remoteVersion = Get-KernelVersion -Headers $headers
} catch {
    $msg = "Unable to reach Kaggle API ($($_.Exception.Message))."
    if ($modelsPresent -and -not $Strict) {
        Write-Warn "$msg Continuing with existing local models."
        exit 0
    }
    Write-Error $msg
    exit 1
}

$onnxFiles = @($outputInfo.Files | Where-Object { $_.fileName -and $_.fileName.ToLowerInvariant().EndsWith(".onnx") })

if ($CheckOnly) {
    Write-Host "Kernel:  $kernelId (version: $(if ($null -ne $remoteVersion) { "v$remoteVersion" } else { 'unknown' }))"
    Write-Host "Total output files: $($outputInfo.Files.Count)"
    Write-Host "ONNX files found ($($onnxFiles.Count)):"
    foreach ($f in $onnxFiles) {
        $mb = if ($f.totalBytes) { "$([Math]::Round($f.totalBytes / 1MB, 2)) MB" } else { "size unknown" }
        Write-Host "  - $($f.fileName) ($mb)"
    }
    exit 0
}

if ($onnxFiles.Count -eq 0) {
    $msg = "No .onnx files found in Kaggle output for '$kernelId'."
    if ($modelsPresent -and -not $Strict) {
        Write-Warn "$msg Keeping existing local models."
        exit 0
    }
    Write-Error $msg
    exit 1
}

# Match each expected model (with fallback fdi_seg.onnx -> teeth_fdi_seg.onnx if needed)
$resolvedTargets = @{}
foreach ($expected in $expectedModels) {
    $match = $onnxFiles | Where-Object { [IO.Path]::GetFileName($_.fileName) -ieq $expected } | Select-Object -First 1
    if (-not $match -and $expected -eq "teeth_fdi_seg.onnx") {
        $match = $onnxFiles | Where-Object { [IO.Path]::GetFileName($_.fileName) -ieq "fdi_seg.onnx" } | Select-Object -First 1
    }
    if ($match) {
        $resolvedTargets[$expected] = $match
    } else {
        Write-Warn "Expected model '$expected' was not found in Kaggle outputs."
    }
}

New-Item -ItemType Directory -Force -Path $exportsDir | Out-Null
New-Item -ItemType Directory -Force -Path $uiModelsDir | Out-Null

$newFilesStamp = @{}
$downloadedCount = 0

foreach ($targetName in $resolvedTargets.Keys) {
    $remote = $resolvedTargets[$targetName]
    $exportDest = Join-Path $exportsDir $targetName
    $uiDest     = Join-Path $uiModelsDir $targetName

    $fingerprint = if ($null -ne $remoteVersion) {
        "v$remoteVersion|$($remote.fileName)|$($remote.totalBytes)"
    } else {
        "$($remote.url)|$($remote.fileName)|$($remote.totalBytes)"
    }

    $prevFingerprint = $null
    if ($stamp -and $stamp.files -and $stamp.files.PSObject.Properties[$targetName]) {
        $prevFingerprint = $stamp.files.$targetName.fingerprint
    }

    $alreadyCurrent = (-not $Force) `
        -and ($prevFingerprint -eq $fingerprint) `
        -and (Test-Path -LiteralPath $exportDest) `
        -and (Test-Path -LiteralPath $uiDest)

    if ($alreadyCurrent) {
        Write-Info "$targetName is already up to date ($(if ($null -ne $remoteVersion) { "v$remoteVersion" } else { 'latest' }))."
    } else {
        $mb = if ($remote.totalBytes) { " ($([Math]::Round($remote.totalBytes / 1MB, 1)) MB)" } else { "" }
        Write-Info "Downloading $($remote.fileName) -> $targetName$mb..."

        $tmpPath = "$exportDest.download.tmp"
        try {
            $dlUrl = $remote.url
            if (-not $dlUrl) {
                $dlUrl = "https://www.kaggle.com/api/v1/kernels/output/download?userName=$([Uri]::EscapeDataString($UserName))&kernelSlug=$([Uri]::EscapeDataString($KernelSlug))&fileName=$([Uri]::EscapeDataString($remote.fileName))"
            }

            # Pre-signed GCS URLs reject Authorization headers; only send Kaggle auth to kaggle.com.
            # Use System.Net.WebClient for full wire-speed streaming downloads in PowerShell 5.1.
            $dlUriObj = [Uri]$dlUrl
            $wc = New-Object System.Net.WebClient
            try {
                if ($dlUriObj.Host -like "*kaggle.com") {
                    $wc.Headers.Add("Authorization", $headers["Authorization"])
                }
                $wc.DownloadFile($dlUrl, $tmpPath)
            } finally {
                $wc.Dispose()
            }

            $fi = Get-Item -LiteralPath $tmpPath
            if ($fi.Length -le 0) {
                throw "Downloaded file '$targetName' is empty."
            }

            Move-Item -LiteralPath $tmpPath -Destination $exportDest -Force
            Copy-Item -LiteralPath $exportDest -Destination $uiDest -Force
            $downloadedCount++
            Write-Info "Updated $targetName in exports/ and wwwroot/models/ ($([Math]::Round($fi.Length / 1MB, 1)) MB)."
        } finally {
            if (Test-Path -LiteralPath $tmpPath) {
                Remove-Item -LiteralPath $tmpPath -Force -ErrorAction SilentlyContinue
            }
        }
    }

    $newFilesStamp[$targetName] = @{
        remoteFileName = $remote.fileName
        totalBytes     = $remote.totalBytes
        version        = $remoteVersion
        fingerprint    = $fingerprint
    }
}

Save-Stamp @{
    kernel         = $kernelId
    version        = $remoteVersion
    lastCheckedUtc = [DateTimeOffset]::UtcNow.ToString("o")
    files          = $newFilesStamp
}

if ($downloadedCount -gt 0) {
    Write-Info "Synced $downloadedCount updated ONNX model(s) from Kaggle ($kernelId)."
} else {
    Write-Info "All ONNX models are up to date ($kernelId)."
}
