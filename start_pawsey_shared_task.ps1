[CmdletBinding()]
param(
    [string]$PawseyUser = "rifatreza",
    [string]$Notebook = "fork-of-alta-shared-task-brain-pool (7).ipynb",
    [int]$Port = 8890
)

$ErrorActionPreference = "Stop"
$launcher = Join-Path $PSScriptRoot "start_pawsey_jupyter.py"

if (-not (Test-Path -LiteralPath $launcher -PathType Leaf)) {
    throw "Cannot find start_pawsey_jupyter.py beside this file."
}

Write-Host "Starting Pawsey GPU JupyterLab for $PawseyUser..."
Write-Host "OpenSSH will ask for the Pawsey password. It is not stored."

python -u $launcher `
    --user $PawseyUser `
    --account "pawsey1001-gpu" `
    --partition "gpu" `
    --time "24:00:00" `
    --remote-project "/scratch/pawsey1001/rifatreza/alta_shared_task_2026/code" `
    --venv "" `
    --pytorch-module "pytorch/2.7.1-rocm6.3.3" `
    --notebook $Notebook `
    --port $Port

if ($LASTEXITCODE -ne 0) {
    throw "Pawsey launcher exited with code $LASTEXITCODE. Read the terminal error above."
}
