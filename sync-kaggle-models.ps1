<#
.SYNOPSIS
    Syncs the latest trained ONNX models from a Kaggle notebook's outputs into
    DentalAI.train/exports/ and dentalAI.UI/com.maddentist.dentalAI.WebUI/wwwroot/models/.

.DESCRIPTION
    Invoked automatically BeforeBuild by dentalAI.UI/Directory.Build.targets (and runnable
    manually from PowerShell). Communicates directly with the Kaggle REST API without requiring
    Python or the Kaggle CLI.

    Performance & offline guarantees:
      - Maintains a local stamp file (exports/.kaggle-models-sync.json) tracking last check time,
        kernel version, and per-file size/URL fingerprints.
      - Skips network calls during the cooldown window (default 5 minutes) when both local models
        already exist, keeping rapid Visual Studio F5 rebuilds near-instant.
      - Degrades gracefully to warnings (exit 0) when offline or missing credentials if local
        models are already present, unless -Strict is passed.

.PARAMETER UserName
    Kaggle account username owning the training notebook (default: "mathieuderbanne").

.PARAMETER KernelSlug
    Kaggle kernel/notebook slug whose output artifacts contain the exported .onnx files
    (default: "dentalai").

.PARAMETER CooldownMinutes
    Minimum minutes between remote Kaggle API checks when local models are already present
    (default: 5). Ignored when -Force or -CheckOnly is specified.

.PARAMETER Force
    Bypasses both the cooldown timer and cached file fingerprints to re-download all models.

.PARAMETER CheckOnly
    Queries Kaggle and prints the remote kernel version and discovered .onnx files without
    downloading anything or modifying local files.

.PARAMETER Strict
    Fails the script (exit 1) if credentials are missing, Kaggle is unreachable, or no .onnx
    files exist — even when local fallback models are present.

.PARAMETER Quiet
    Suppresses informational [KaggleSync] log lines (warnings and errors are still emitted).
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

# Ensure TLS 1.2+ is enabled on Windows PowerShell 5.1 (older defaults fail against Kaggle HTTPS).
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

# Resolve solution-relative directories so the script works regardless of the caller's working directory.
$scriptDir    = Split-Path -Parent $MyInvocation.MyCommand.Path
$solutionRoot = Split-Path -Parent $scriptDir
$exportsDir   = Join-Path $scriptDir "exports"
# Both WebUI and WinUI consume models from WebUI/wwwroot/models/ (WinUI links them as MauiAsset).
$uiModelsDir  = Join-Path $solutionRoot "dentalAI.UI\com.maddentist.dentalAI.WebUI\wwwroot\models"
$stampPath    = Join-Path $exportsDir ".kaggle-models-sync.json"

# Canonical ONNX filenames expected by DentalInferenceService.cs.
$expectedModels = @("teeth_fdi_seg.onnx", "disease_seg.onnx")

<#
.SYNOPSIS
    Writes a tagged informational message to stdout unless -Quiet is active.
#>
function Write-Info([string]$Message) {
    if (-not $Quiet) {
        Write-Host "[KaggleSync] $Message"
    }
}

<#
.SYNOPSIS
    Writes a tagged non-fatal warning message (visible in MSBuild/Visual Studio Output).
#>
function Write-Warn([string]$Message) {
    Write-Warning "[KaggleSync] $Message"
}

<#
.SYNOPSIS
    Returns $true only if every expected ONNX model file already exists in wwwroot/models/.
#>
function Test-LocalModelsPresent {
    foreach ($name in $expectedModels) {
        if (-not (Test-Path (Join-Path $uiModelsDir $name))) {
            return $false
        }
    }
    return $true
}

<#
.SYNOPSIS
    Reads and parses the local sync stamp JSON file, returning $null if absent or corrupted.
#>
function Load-Stamp {
    if (-not (Test-Path $stampPath)) { return $null }
    try {
        return Get-Content -LiteralPath $stampPath -Raw | ConvertFrom-Json
    } catch {
        return $null
    }
}

<#
.SYNOPSIS
    Persists updated sync metadata (kernel version, timestamp, per-model fingerprints) to disk.
#>
function Save-Stamp($StampObj) {
    New-Item -ItemType Directory -Force -Path $exportsDir | Out-Null
    $StampObj | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $stampPath -Encoding UTF8
}

<#
.SYNOPSIS
    Discovers Kaggle API credentials and builds HTTP Authorization headers.
.DESCRIPTION
    Checks credential sources in priority order:
      1. Solution-root `kaggle.json` (d:\source\dentalAI\kaggle.json)
      2. User-profile `~/.kaggle/kaggle.json`
      3. `KAGGLE_API_TOKEN` environment variable (Bearer token)
      4. `~/.kaggle/access_token` file (Bearer token)
      5. `KAGGLE_USERNAME` + `KAGGLE_KEY` environment variables (HTTP Basic auth)
    Supports both modern Kaggle API tokens (`KGAT_*` -> Bearer) and legacy username/key pairs (Basic).
#>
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

<#
.SYNOPSIS
    Pages through Kaggle's `/api/v1/kernels/output` endpoint to retrieve every output file
    produced by the notebook's latest run.
#>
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

<#
.SYNOPSIS
    Queries Kaggle's `/api/v1/kernels/pull` metadata endpoint to obtain the notebook's current
    integer version number for reliable change detection. Returns $null if unavailable.
#>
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
        # Version metadata is optional; caller falls back to per-file URL + byte-size fingerprints.
    }
    return $null
}

# ===========================================================================
# Step 1: Cooldown Gate (avoids network round-trips during rapid F5 rebuilds)
# ===========================================================================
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
        # Ignore malformed timestamp and proceed with a fresh remote check.
    }
}

# ===========================================================================
# Step 2: Load Kaggle API Credentials
# ===========================================================================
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

# ===========================================================================
# Step 3: Query Kaggle Kernel Output Listing & Version Metadata
# ===========================================================================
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

# Filter remote notebook artifacts down to ONNX model files.
$onnxFiles = @($outputInfo.Files | Where-Object { $_.fileName -and $_.fileName.ToLowerInvariant().EndsWith(".onnx") })

# Dry-run inspection mode (-CheckOnly): display inventory and exit without downloading.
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

# ===========================================================================
# Step 4: Match Expected Model Filenames & Download Updated Artifacts
# ===========================================================================
# Includes legacy fallback mapping `fdi_seg.onnx` -> `teeth_fdi_seg.onnx` for older notebook versions.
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

    # Build a deterministic fingerprint combining kernel version (or URL) + filename + byte size.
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

        # Stream into a temporary file first so interrupted downloads never corrupt existing local models.
        $tmpPath = "$exportDest.download.tmp"
        try {
            $dlUrl = $remote.url
            if (-not $dlUrl) {
                $dlUrl = "https://www.kaggle.com/api/v1/kernels/output/download?userName=$([Uri]::EscapeDataString($UserName))&kernelSlug=$([Uri]::EscapeDataString($KernelSlug))&fileName=$([Uri]::EscapeDataString($remote.fileName))"
            }

            # IMPORTANT: Kaggle often returns pre-signed Google Cloud Storage URLs that reject
            # Authorization headers (400 Bad Request), so only attach Kaggle auth for *kaggle.com hosts.
            # System.Net.WebClient streams directly to disk at full wire speed in PowerShell 5.1.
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

            # Atomically move into DentalAI.train/exports/ and mirror into WebUI/wwwroot/models/.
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

# ===========================================================================
# Step 5: Persist Updated Stamp File
# ===========================================================================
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
