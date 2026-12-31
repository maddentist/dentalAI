<#
.SYNOPSIS
    Syncs the latest trained ONNX models and evaluation JSON reports from a Kaggle notebook's
    outputs into DentalAI.train/exports/ and dentalAI.UI/com.maddentist.dentalAI.WebUI/wwwroot/models/.

.DESCRIPTION
    Invoked automatically BeforeBuild by dentalAI.UI/Directory.Build.targets (and runnable
    manually from PowerShell). Communicates directly with the Kaggle REST API without requiring
    Python or the Kaggle CLI.

    Synced artifacts:
      - Required ONNX models: `teeth_fdi_seg.onnx`, `disease_seg.onnx`
      - Optional evaluation reports: `fdi_eval_report.json`, `disease_eval_report.json`
      - Generated summary manifest: `models_metadata.json` (kernel slug, version number,
        training timestamp, and sync timestamp consumed by DentalAI's Model Info dialog)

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
    Kaggle kernel/notebook slug whose output artifacts contain the exported .onnx and JSON files
    (default: "dentalai").

.PARAMETER CooldownMinutes
    Minimum minutes between remote Kaggle API checks when local models are already present
    (default: 5). Ignored when -Force or -CheckOnly is specified.

.PARAMETER Force
    Bypasses both the cooldown timer and cached file fingerprints to re-download all models and reports.

.PARAMETER CheckOnly
    Queries Kaggle and prints the remote kernel version, last run date, discovered .onnx files,
    and discovered evaluation JSON reports without downloading anything or modifying local files.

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
# Both WebUI and WinUI consume models and evaluation JSONs from WebUI/wwwroot/models/ (WinUI links them as MauiAsset).
$uiModelsDir  = Join-Path $solutionRoot "dentalAI.UI\com.maddentist.dentalAI.WebUI\wwwroot\models"
$stampPath    = Join-Path $exportsDir ".kaggle-models-sync.json"

# Canonical ONNX filenames expected by DentalInferenceService.cs.
$expectedModels = @("teeth_fdi_seg.onnx", "disease_seg.onnx")

# Optional Tier 2 ONNX model (native-resolution tooth-crop pathology classifier with CLAHE).
$optionalModels = @("disease_crop_cls.onnx")

# Optional evaluation report JSONs produced by dental_trainer.py's evaluate_pipeline() and Tier 2 trainer.
$optionalReports = @("fdi_eval_report.json", "disease_eval_report.json", "disease_crop_eval_report.json")

# Generated manifest filename containing kernel version and training date for the UI Model Info dialog.
$metadataFileName = "models_metadata.json"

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
    Persists updated sync metadata (kernel version, timestamp, per-file fingerprints) to disk.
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
    integer version number and last run UTC timestamp.
#>
function Get-KernelMetadata([hashtable]$Headers) {
    $result = @{
        Version     = $null
        LastRunUtc  = $null
    }
    try {
        $uri = "https://www.kaggle.com/api/v1/kernels/pull?userName=$([Uri]::EscapeDataString($UserName))&kernelSlug=$([Uri]::EscapeDataString($KernelSlug))"
        $resp = Invoke-RestMethod -Uri $uri -Headers $Headers -Method Get -TimeoutSec 20
        if ($resp.metadata) {
            if ($null -ne $resp.metadata.currentVersionNumber) {
                $result.Version = [int]$resp.metadata.currentVersionNumber
            } elseif ($null -ne $resp.metadata.versionNumber) {
                $result.Version = [int]$resp.metadata.versionNumber
            }

            # Check common Kaggle timestamp fields in priority order and normalize to ISO-8601 UTC.
            foreach ($dateProp in @("lastRunTime", "dateModified", "dateCreated")) {
                $rawVal = $resp.metadata.$dateProp
                if ($rawVal) {
                    try {
                        $parsed = [DateTimeOffset]::Parse($rawVal.ToString())
                        $result.LastRunUtc = $parsed.ToUniversalTime().ToString("o")
                        break
                    } catch {
                        # Ignore unparseable timestamp field and try the next candidate.
                    }
                }
            }
        }
    } catch {
        # Metadata is optional; caller falls back to per-file URL + byte-size fingerprints.
    }
    return $result
}

<#
.SYNOPSIS
    Downloads a single Kaggle kernel output artifact atomically into exports/ and mirrors it
    into WebUI/wwwroot/models/, skipping the transfer when its cached fingerprint is unchanged.
#>
function Sync-RemoteArtifact {
    param(
        [string]$TargetName,
        [object]$RemoteFile,
        [hashtable]$Headers,
        [object]$RemoteVersion,
        [object]$PreviousStamp,
        [switch]$ForceDownload
    )

    $exportDest = Join-Path $exportsDir $TargetName
    $uiDest     = Join-Path $uiModelsDir $TargetName

    # Build a deterministic fingerprint combining kernel version (or URL) + filename + byte size.
    $fingerprint = if ($null -ne $RemoteVersion) {
        "v$RemoteVersion|$($RemoteFile.fileName)|$($RemoteFile.totalBytes)"
    } else {
        "$($RemoteFile.url)|$($RemoteFile.fileName)|$($RemoteFile.totalBytes)"
    }

    $prevFingerprint = $null
    if ($PreviousStamp -and $PreviousStamp.files -and $PreviousStamp.files.PSObject.Properties[$TargetName]) {
        $prevFingerprint = $PreviousStamp.files.$TargetName.fingerprint
    }

    $alreadyCurrent = (-not $ForceDownload) `
        -and ($prevFingerprint -eq $fingerprint) `
        -and (Test-Path -LiteralPath $exportDest) `
        -and (Test-Path -LiteralPath $uiDest)

    $downloaded = $false
    if ($alreadyCurrent) {
        Write-Info "$TargetName is already up to date ($(if ($null -ne $RemoteVersion) { "v$RemoteVersion" } else { 'latest' }))."
    } else {
        $sizeLabel = if ($RemoteFile.totalBytes) {
            if ($RemoteFile.totalBytes -ge 1MB) {
                " ($([Math]::Round($RemoteFile.totalBytes / 1MB, 1)) MB)"
            } else {
                " ($([Math]::Round($RemoteFile.totalBytes / 1KB, 1)) KB)"
            }
        } else {
            ""
        }
        Write-Info "Downloading $($RemoteFile.fileName) -> $TargetName$sizeLabel..."

        # Stream into a temporary file first so interrupted downloads never corrupt existing local artifacts.
        $tmpPath = "$exportDest.download.tmp"
        try {
            $dlUrl = $RemoteFile.url
            if (-not $dlUrl) {
                $dlUrl = "https://www.kaggle.com/api/v1/kernels/output/download?userName=$([Uri]::EscapeDataString($UserName))&kernelSlug=$([Uri]::EscapeDataString($KernelSlug))&fileName=$([Uri]::EscapeDataString($RemoteFile.fileName))"
            }

            # IMPORTANT: Kaggle often returns pre-signed Google Cloud Storage URLs that reject
            # Authorization headers (400 Bad Request), so only attach Kaggle auth for *kaggle.com hosts.
            # System.Net.WebClient streams directly to disk at full wire speed in PowerShell 5.1.
            $dlUriObj = [Uri]$dlUrl
            $wc = New-Object System.Net.WebClient
            try {
                if ($dlUriObj.Host -like "*kaggle.com") {
                    $wc.Headers.Add("Authorization", $Headers["Authorization"])
                }
                $wc.DownloadFile($dlUrl, $tmpPath)
            } finally {
                $wc.Dispose()
            }

            $fi = Get-Item -LiteralPath $tmpPath
            if ($fi.Length -le 0) {
                throw "Downloaded file '$TargetName' is empty."
            }

            # Atomically move into DentalAI.train/exports/ and mirror into WebUI/wwwroot/models/.
            Move-Item -LiteralPath $tmpPath -Destination $exportDest -Force
            Copy-Item -LiteralPath $exportDest -Destination $uiDest -Force
            $downloaded = $true

            $finalSize = if ($fi.Length -ge 1MB) {
                "$([Math]::Round($fi.Length / 1MB, 1)) MB"
            } else {
                "$([Math]::Round($fi.Length / 1KB, 1)) KB"
            }
            Write-Info "Updated $TargetName in exports/ and wwwroot/models/ ($finalSize)."
        } finally {
            if (Test-Path -LiteralPath $tmpPath) {
                Remove-Item -LiteralPath $tmpPath -Force -ErrorAction SilentlyContinue
            }
        }
    }

    return @{
        Downloaded = $downloaded
        StampEntry = @{
            remoteFileName = $RemoteFile.fileName
            totalBytes     = $RemoteFile.totalBytes
            version        = $RemoteVersion
            fingerprint    = $fingerprint
        }
    }
}

<#
.SYNOPSIS
    Extracts the newest `trained_at_utc` timestamp embedded inside any downloaded evaluation report
    JSON, falling back to the Kaggle kernel's last run timestamp when reports lack the field.
#>
function Resolve-TrainedAtUtc([string]$KernelLastRunUtc) {
    $latestDate = $null
    foreach ($reportName in $optionalReports) {
        $reportPath = Join-Path $exportsDir $reportName
        if (-not (Test-Path -LiteralPath $reportPath)) { continue }
        try {
            $parsedReport = Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json
            if ($parsedReport.trained_at_utc) {
                $dt = [DateTimeOffset]::Parse($parsedReport.trained_at_utc.ToString()).ToUniversalTime()
                if ($null -eq $latestDate -or $dt -gt $latestDate) {
                    $latestDate = $dt
                }
            }
        } catch {
            # Ignore malformed report JSON; fall back cleanly to Kaggle kernel timestamp.
        }
    }

    if ($null -ne $latestDate) {
        return $latestDate.ToString("o")
    }
    return $KernelLastRunUtc
}

<#
.SYNOPSIS
    Writes models_metadata.json to both exports/ and WebUI/wwwroot/models/ so the Blazor/WinUI
    Model Info dialog can display the kernel version, training date, and available report filenames.
#>
function Save-ModelsMetadata([string]$KernelId, [object]$RemoteVersion, [string]$TrainedAtUtc) {
    $metadata = [ordered]@{
        kernel                = $KernelId
        version               = $RemoteVersion
        trainedAtUtc          = $TrainedAtUtc
        syncedAtUtc           = [DateTimeOffset]::UtcNow.ToString("o")
        fdiReportFile         = if (Test-Path -LiteralPath (Join-Path $uiModelsDir "fdi_eval_report.json")) { "fdi_eval_report.json" } else { $null }
        diseaseReportFile     = if (Test-Path -LiteralPath (Join-Path $uiModelsDir "disease_eval_report.json")) { "disease_eval_report.json" } else { $null }
        diseaseCropReportFile = if (Test-Path -LiteralPath (Join-Path $uiModelsDir "disease_crop_eval_report.json")) { "disease_crop_eval_report.json" } else { $null }
        hasDiseaseCropModel   = Test-Path -LiteralPath (Join-Path $uiModelsDir "disease_crop_cls.onnx")
    }

    $jsonText = $metadata | ConvertTo-Json -Depth 4
    $exportMetaPath = Join-Path $exportsDir $metadataFileName
    $uiMetaPath     = Join-Path $uiModelsDir $metadataFileName

    # Use UTF-8 without BOM so browsers and System.Text.Json parse cleanly everywhere.
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [IO.File]::WriteAllText($exportMetaPath, $jsonText, $utf8NoBom)
    [IO.File]::WriteAllText($uiMetaPath, $jsonText, $utf8NoBom)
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
# Step 3: Query Kaggle Kernel Output Listing & Metadata (Version + Date)
# ===========================================================================
try {
    Write-Info "Checking Kaggle outputs for '$kernelId'..."
    $outputInfo = Get-AllKernelOutputFiles -Headers $headers
    $kernelMeta = Get-KernelMetadata -Headers $headers
    $remoteVersion = $kernelMeta.Version
    $remoteLastRunUtc = $kernelMeta.LastRunUtc
} catch {
    $msg = "Unable to reach Kaggle API ($($_.Exception.Message))."
    if ($modelsPresent -and -not $Strict) {
        Write-Warn "$msg Continuing with existing local models."
        exit 0
    }
    Write-Error $msg
    exit 1
}

# Partition remote notebook artifacts into ONNX models and evaluation JSON reports.
$onnxFiles = @($outputInfo.Files | Where-Object { $_.fileName -and $_.fileName.ToLowerInvariant().EndsWith(".onnx") })
$reportFiles = @($outputInfo.Files | Where-Object { $_.fileName -and $_.fileName.ToLowerInvariant().EndsWith("_eval_report.json") })

# Dry-run inspection mode (-CheckOnly): display inventory and exit without downloading.
if ($CheckOnly) {
    Write-Host "Kernel:   $kernelId (version: $(if ($null -ne $remoteVersion) { "v$remoteVersion" } else { 'unknown' }))"
    Write-Host "Last run: $(if ($remoteLastRunUtc) { $remoteLastRunUtc } else { 'unknown' })"
    Write-Host "Total output files: $($outputInfo.Files.Count)"
    Write-Host "ONNX files found ($($onnxFiles.Count)):"
    foreach ($f in $onnxFiles) {
        $mb = if ($f.totalBytes) { "$([Math]::Round($f.totalBytes / 1MB, 2)) MB" } else { "size unknown" }
        Write-Host "  - $($f.fileName) ($mb)"
    }
    Write-Host "Evaluation report JSONs found ($($reportFiles.Count)):"
    foreach ($f in $reportFiles) {
        $kb = if ($f.totalBytes) { "$([Math]::Round($f.totalBytes / 1KB, 1)) KB" } else { "size unknown" }
        Write-Host "  - $($f.fileName) ($kb)"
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
# Step 4: Match Expected Models & Optional Evaluation Reports
# ===========================================================================
# Includes legacy fallback mapping `fdi_seg.onnx` -> `teeth_fdi_seg.onnx` for older notebook versions.
$resolvedTargets = [ordered]@{}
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

# Match optional Tier 2 ONNX models (non-fatal if absent on Tier 1 Kaggle runs).
foreach ($optModel in $optionalModels) {
    $match = $onnxFiles | Where-Object { [IO.Path]::GetFileName($_.fileName) -ieq $optModel } | Select-Object -First 1
    if ($match) {
        $resolvedTargets[$optModel] = $match
    } else {
        Write-Info "Optional Tier 2 model '$optModel' not present in Kaggle outputs (skipping)."
    }
}

# Match optional evaluation JSON reports (non-fatal if absent on older Kaggle runs).
foreach ($reportName in $optionalReports) {
    $match = $reportFiles | Where-Object { [IO.Path]::GetFileName($_.fileName) -ieq $reportName } | Select-Object -First 1
    if ($match) {
        $resolvedTargets[$reportName] = $match
    } else {
        Write-Info "Optional evaluation report '$reportName' not present in Kaggle outputs (skipping)."
    }
}

New-Item -ItemType Directory -Force -Path $exportsDir | Out-Null
New-Item -ItemType Directory -Force -Path $uiModelsDir | Out-Null

$newFilesStamp = @{}
$downloadedModels = 0
$downloadedReports = 0

foreach ($targetName in $resolvedTargets.Keys) {
    $isReport = $optionalReports -contains $targetName
    $isOptional = $isReport -or ($optionalModels -contains $targetName)
    try {
        $syncResult = Sync-RemoteArtifact `
            -TargetName $targetName `
            -RemoteFile $resolvedTargets[$targetName] `
            -Headers $headers `
            -RemoteVersion $remoteVersion `
            -PreviousStamp $stamp `
            -ForceDownload:$Force

        if ($syncResult.Downloaded) {
            if ($isReport) { $downloadedReports++ } else { $downloadedModels++ }
        }
        $newFilesStamp[$targetName] = $syncResult.StampEntry
    } catch {
        # Optional artifact download errors should warn rather than break builds if core models succeeded.
        if ($isOptional) {
            Write-Warn "Could not download optional artifact '$targetName': $($_.Exception.Message)"
        } else {
            throw
        }
    }
}

# ===========================================================================
# Step 5: Write models_metadata.json & Persist Sync Stamp
# ===========================================================================
$trainedAtUtc = Resolve-TrainedAtUtc -KernelLastRunUtc $remoteLastRunUtc
Save-ModelsMetadata -KernelId $kernelId -RemoteVersion $remoteVersion -TrainedAtUtc $trainedAtUtc

Save-Stamp @{
    kernel         = $kernelId
    version        = $remoteVersion
    trainedAtUtc   = $trainedAtUtc
    lastCheckedUtc = [DateTimeOffset]::UtcNow.ToString("o")
    files          = $newFilesStamp
}

if ($downloadedModels -gt 0 -or $downloadedReports -gt 0) {
    Write-Info "Synced $downloadedModels ONNX model(s) and $downloadedReports evaluation report(s) from Kaggle ($kernelId)."
} else {
    Write-Info "All ONNX models and evaluation reports are up to date ($kernelId)."
}
