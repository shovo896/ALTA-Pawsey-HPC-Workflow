[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [string]$Notebook = "alta_final1.ipynb",

    [string]$RemoteUser = "ashovo",
    [string]$RemoteHost = "setonix.pawsey.org.au",
    [string]$RemoteProject = "/scratch/pawsey1001/ashovo/nas-empathy/code/ALTA"
)

$ErrorActionPreference = "Stop"

if ($Notebook -notmatch '\.ipynb$') {
    throw "Notebook must be an .ipynb file: $Notebook"
}

$slurmFile = Join-Path $PSScriptRoot "run_pawsey_batch.slurm"
$notebookPath = Join-Path $PSScriptRoot $Notebook
$notebookName = Split-Path -Leaf $Notebook
$remote = "${RemoteUser}@${RemoteHost}"
$remoteSlurm = "${RemoteProject}/run_pawsey_batch.slurm"

Write-Host "Uploading batch script..."
& scp $slurmFile "${remote}:${remoteSlurm}"
if ($LASTEXITCODE -ne 0) {
    throw "scp failed with exit code $LASTEXITCODE"
}

if (Test-Path -LiteralPath $notebookPath -PathType Leaf) {
    Write-Host "Uploading notebook: $notebookName"
    & scp $notebookPath "${remote}:${RemoteProject}/${notebookName}"
    if ($LASTEXITCODE -ne 0) {
        throw "Notebook upload failed with exit code $LASTEXITCODE"
    }
} else {
    Write-Host "Notebook is not in the local repo; assuming it already exists remotely: $notebookName"
}

Write-Host "Submitting notebook: $notebookName"
$submitCommand = "cd '$RemoteProject' && sbatch --export=NOTEBOOK='$notebookName' run_pawsey_batch.slurm"
& ssh $remote $submitCommand
if ($LASTEXITCODE -ne 0) {
    throw "sbatch submission failed with exit code $LASTEXITCODE"
}

Write-Host "The job was submitted. Save the job ID printed above."
