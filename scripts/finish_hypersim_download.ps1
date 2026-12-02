param(
    [Parameter(Mandatory = $true)][int]$DownloadPid,
    [Parameter(Mandatory = $true)][datetime]$DownloadStarted,
    [int]$PilotPid = 0,
    [datetime]$PilotStarted,
    [string]$DataFolder = 'E:\sth_interesting\hypersim_train'
)

$ErrorActionPreference = 'Stop'
$python = 'E:\pytorch_CUDA\Scripts\python.exe'
$script = Join-Path $PSScriptRoot 'download_hypersim_train.py'
$complete = Join-Path $DataFolder 'complete.json'
$status = Join-Path $DataFolder 'verification.json'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONIOENCODING = 'utf-8'

function Wait-ForOriginalProcess([int]$ProcessId, [datetime]$Started) {
    $active = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
    if ($active -and ([math]::Abs(($active.StartTime - $Started).TotalSeconds) -lt 2)) {
        Wait-Process -InputObject $active
    }
}

function Save-Status([string]$Stage, [string]$Message) {
    $info = [pscustomobject]@{
        stage = $Stage
        message = $Message
        checkedAt = (Get-Date).ToString('o')
    }
    $temp = "$status.part"
    $info | ConvertTo-Json | Set-Content -LiteralPath $temp -Encoding UTF8
    Move-Item -LiteralPath $temp -Destination $status -Force
}

try {
    Save-Status 'downloading' 'Waiting for the full download so that the saved files can be verified.'
    Wait-ForOriginalProcess $DownloadPid $DownloadStarted
    if ($PilotPid -gt 0) { Wait-ForOriginalProcess $PilotPid $PilotStarted }

    for ($attempt = 1; $attempt -le 2 -and -not (Test-Path -LiteralPath $complete); $attempt++) {
        Save-Status 'retrying' "Resuming missing frames, attempt $attempt of 2."
        & $python -B $script --data $DataFolder --workers 24
        if ($LASTEXITCODE -eq 0) { break }
    }
    if (-not (Test-Path -LiteralPath $complete)) {
        throw 'Incomplete public training split after the retries. See download_progress.json and the logs.'
    }

    Save-Status 'verifying' 'Reading every stored RGB and depth hash.'
    & $python -B $script --data $DataFolder --verify
    if ($LASTEXITCODE -ne 0) { throw 'Full checksum verification failed.' }
    Save-Status 'verified' 'All 59,543 RGB and optical-axis Z depth pairs passed full verification.'
} catch {
    Save-Status 'failed' $_.Exception.Message
    throw
}
