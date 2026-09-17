# ALTA Local Windows Guide

This file explains how to run ALTA notebooks on Pawsey Setonix from the local
Windows repository at `E:\ALTA`.

For long-running training, use `sbatch`. After submission, the job runs on
Pawsey without depending on the browser, VS Code, JupyterLab, or an SSH
tunnel.

Never put a Pawsey password, Jupyter token, or API key in this file, a
notebook, a screenshot, or GitHub.

## Files

- `run_pawsey_batch.slurm`: non-interactive GPU batch job.
- `submit_pawsey_batch.ps1`: uploads the batch file and submits it.
- `start_pawsey_jupyter.py`: interactive JupyterLab launcher.
- `start_pawsey_shared_task.ps1`: one-command launcher for the `rifatreza` shared-task setup.
- `pawsey_setup_from_scratch.md`: complete beginner guide from account/project setup to jobs.
- `README.md`: full project documentation.
- `local_readme.md`: this local quick guide.

If another person is setting up Pawsey for the first time, start with
`pawsey_setup_from_scratch.md`, then use this file for the local Windows batch
workflow.

### One-command interactive launcher for the shared-task setup

From a local PowerShell in `E:\ALTA`, run:

```powershell
.\start_pawsey_shared_task.ps1
```

The script requests the GPU allocation, starts JupyterLab on the allocated
node, opens a separate SSH tunnel window, and opens the notebook in the local
browser. Enter the Pawsey password when OpenSSH asks for it. Keep both terminal
windows open while using JupyterLab.

To use a different Pawsey username or notebook:

```powershell
.\start_pawsey_shared_task.ps1 -PawseyUser "YOUR_USERNAME" -Notebook "YOUR_NOTEBOOK.ipynb"
```

## Recommended background workflow

### Save the notebook first

The batch job uses the last saved copy. If JupyterLab shows `File Save Error`,
do not assume the latest browser edits were saved. Save successfully before
submitting.

The submit helper uploads a notebook when it exists in `E:\ALTA`. If it does
not exist locally, the helper assumes the named notebook already exists in the
remote project directory.

### Submit from local PowerShell

Open one local Windows PowerShell window:

```powershell
Set-Location E:\ALTA
.\submit_pawsey_batch.ps1 -Notebook alta_final1.ipynb
```

For a notebook already on Pawsey, such as `alta_03.ipynb`:

```powershell
.\submit_pawsey_batch.ps1 -Notebook alta_03.ipynb
```

The helper uploads the Slurm file, uploads a local notebook if available, and
submits the job. OpenSSH asks for the Pawsey password; typed characters are
hidden and the password is not stored.

If PowerShell blocks the script, use:

```powershell
powershell -ExecutionPolicy Bypass -File .\submit_pawsey_batch.ps1 -Notebook alta_final1.ipynb
```

The command prints:

```text
Submitted batch job JOBID
```

Save the actual job ID. Do not submit duplicate copies of the same notebook.

## Monitor the job

Log in to Pawsey:

```powershell
ssh ashovo@setonix.pawsey.org.au
```

Check status:

```bash
squeue -j JOBID
```

Common states:

- `PD`: pending and waiting for a GPU resource.
- `R`: running.
- `CG`: completing or cleaning up.
- No row: no longer queued or running.

Follow the output log:

```bash
tail -f /scratch/pawsey1001/ashovo/nas-empathy/logs/alta-batch-JOBID.out
```

Follow the error log if needed:

```bash
tail -f /scratch/pawsey1001/ashovo/nas-empathy/logs/alta-batch-JOBID.err
```

After completion, inspect resource usage:

```bash
sacct -j JOBID --format=JobID,State,Elapsed,ExitCode,MaxRSS,AllocTRES
```

## Results and cancellation

Results are written to:

```text
/software/projects/pawsey1001/ashovo/results/JOBID/
```

Download them from local PowerShell:

```powershell
Set-Location E:\ALTA
scp -r ashovo@setonix.pawsey.org.au:/software/projects/pawsey1001/ashovo/results/JOBID .\results\JOBID\
```

Cancel a job only after checking its ID:

```bash
scancel JOBID
squeue -j JOBID
```

## Interactive JupyterLab

Use interactive mode for debugging and inspection. It is not the best choice
for unattended training.

```powershell
Set-Location E:\ALTA
python -u .\start_pawsey_jupyter.py --notebook alta_final1.ipynb
```

Keep the launcher PowerShell window open; it may be minimized. Closing it
releases the interactive GPU allocation. The launcher uses SSH keepalive, but
it cannot repair a lost internet connection. The local computer must also stay
awake for interactive Jupyter to remain reachable.

After an `sbatch` job has been submitted, the local PowerShell and browser can
be closed safely.

## Memory and kernel failures

Increasing wall time does not increase GPU memory. If a log contains `OOM`,
`out-of-memory`, `Killed`, `Signal 9`, or `HIP out of memory`, reduce memory
usage instead:

1. Use a smaller model or its supported quantized format.
2. Set training batch size to `1`.
3. Reduce sequence length where possible.
4. Request multiple GPUs only when the model code supports sharding.

This may release unused cache, but cannot make an oversized model fit:

```python
import gc
import torch

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
```

## Troubleshooting

### `Pending job allocation`

The scheduler is waiting for a GPU. This is normal and is not a Python error.

### `Failed to fetch`, `Connecting`, or `Saving failed`

The interactive Jupyter server or local SSH tunnel lost connection. Do not run
all cells again immediately. Check the launcher and tunnel PowerShell windows.
The batch workflow avoids this browser/tunnel dependency.

### `No Kernel` or `Error Starting Kernel`

The allocation or kernel ended. Check the Slurm output/error logs. A kernel
that dies during model loading is often a memory problem.

### Notebook not found

The notebook name must match the saved remote filename exactly and must be in:

```text
/scratch/pawsey1001/ashovo/nas-empathy/code/ALTA/
```

## Git tracking

Track code and documentation, not credentials or generated data:

```powershell
Set-Location E:\ALTA
git status
git add README.md local_readme.md run_pawsey_batch.slurm submit_pawsey_batch.ps1 start_pawsey_jupyter.py
git commit -m "Document Pawsey batch workflow"
git push
```

Do not commit passwords, API keys, Jupyter tokens, private datasets, caches,
or large generated output directories.

## Credential placeholder

Use an environment variable for an API key; never hard-code a real key:

```powershell
$env:DEEPSEEK_API_KEY = "YOUR_API_KEY_HERE"
```

The value above is only a non-working placeholder. If a real password, token,
or API key is exposed, change or revoke it immediately.
