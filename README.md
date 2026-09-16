# ALTA on Pawsey Setonix

This guide explains how a beginner can use this repository on Pawsey Setonix
from a Windows computer. It covers the complete workflow:

1. Accepting the Pawsey account invitation;
2. Logging in from Windows with SSH;
3. Creating the Python/PyTorch environment;
4. Uploading the notebook and datasets;
5. Requesting an AMD GPU;
6. Running JupyterLab through an SSH tunnel;
7. Running `alta_final1.ipynb` cell by cell;
8. Submitting a long training job with Slurm.

The project uses an AMD Instinct MI250X GPU. It uses ROCm/HIP, not NVIDIA
CUDA. PyTorch still uses the familiar `torch.cuda` API for this AMD GPU.

## Project information

```text
Pawsey username: ashovo
Pawsey host:     setonix.pawsey.org.au
Project code:    pawsey1001
GPU account:     pawsey1001-gpu
Remote project:  /scratch/pawsey1001/ashovo/nas-empathy/code/ALTA
Virtual env:     /software/projects/pawsey1001/ashovo/venvs/nas-empathy
```

The invitation screenshot for this project showed the title:

```text
Neural architecture search to detect empathy in videos
```

Demo placeholders only (not real credentials and will not work):

```text
Demo password: DEMO_PASSWORD_DO_NOT_USE
Demo API key:  DEMO_API_KEY_DO_NOT_USE
```

Never put a real password, SSH token, API key, or Jupyter token in this file,
in a notebook, or in GitHub.

## 1. Create and activate the Pawsey account

Open the Pawsey invitation email in Outlook or your email provider.

1. Click **Accept Invite**.
2. Create a Pawsey account, or sign in if you already have one.
3. Verify your email address.
4. Accept the invitation to join the research team/project.
5. Set or confirm your Pawsey password.
6. Confirm that the Pawsey username is `ashovo`.

If the invitation link has expired or does not work, contact Pawsey support.
Do not send your password by email, chat, or screenshot.

This guide does not access your email account. You must complete the
invitation and account verification yourself.

## 2. Understand the two terminals

There are two different environments:

- **Local Windows PowerShell**: commands start with `PS C:\Users\...>`.
- **Remote Pawsey shell**: commands start with something like
  `ashovo@setonix-02:~>`.

Windows PowerShell can be opened from the Start menu by searching for
**Windows PowerShell** or **Windows Terminal**. You can also use the VS Code
terminal, but separate Windows PowerShell windows are easier for keeping the
Jupyter server and SSH tunnel visible.

When an SSH or Jupyter password prompt is shown, typed characters are hidden.
This is normal. Type the password and press Enter.

## 3. Check Windows SSH

Run these commands in **local Windows PowerShell**:

```powershell
ssh -V
Get-Command scp
```

If `ssh` is not recognized, install or enable the Windows optional feature
called **OpenSSH Client**.

## 4. Test the Pawsey login

Run this in local PowerShell:

```powershell
ssh ashovo@setonix.pawsey.org.au
```

The first login may ask whether you trust the host key. Type `yes` and press
Enter. Then type the Pawsey password. On success, the prompt will look like:

```text
ashovo@setonix-02:~>
```

To leave the remote login shell:

```bash
exit
```

## 5. One-time environment setup

The following setup is normally done once. First log in to Pawsey as shown in
the previous section. Run each command separately and wait for the prompt
before entering the next command.

### 5.1 Create remote directories

Run on Pawsey:

```bash
mkdir -p /software/projects/pawsey1001/ashovo/venvs
mkdir -p /software/projects/pawsey1001/ashovo/results
mkdir -p /scratch/pawsey1001/ashovo/nas-empathy/code/ALTA
mkdir -p /scratch/pawsey1001/ashovo/nas-empathy/data
mkdir -p /scratch/pawsey1001/ashovo/nas-empathy/checkpoints
mkdir -p /scratch/pawsey1001/ashovo/nas-empathy/logs
```

### 5.2 Load the Pawsey PyTorch module

```bash
module load pytorch/2.7.1-rocm6.3.3
```

This module provides the Pawsey-supported PyTorch and ROCm stack.

### 5.3 Create the virtual environment

If the environment does not already exist, create it with:

```bash
python3 -m venv --system-site-packages /software/projects/pawsey1001/ashovo/venvs/nas-empathy
```

Activate it with:

```bash
. /software/projects/pawsey1001/ashovo/venvs/nas-empathy/bin/activate
```

The prompt should start with:

```text
(nas-empathy)
```

The dot (`.`) is intentional. Some Singularity shells use `/bin/sh`, where
`source` may not be available.

### 5.4 Install Python packages

Make sure `(nas-empathy)` is visible before running this:

```bash
python -m pip install --upgrade pip
python -m pip install --no-cache-dir \
  numpy==1.26.4 pandas scikit-learn opencv-python-headless \
  transformers optuna einops tensorboard tqdm av ipykernel
```

Use `python -m pip`, not a random system `pip`, so that packages are installed
into the intended environment.

### 5.5 Register the Jupyter kernel

```bash
/software/projects/pawsey1001/ashovo/venvs/nas-empathy/bin/python -m ipykernel install --user --name pawsey-pytorch-alta --display-name "Python (Pawsey PyTorch/ROCm)"
```

You should see a message containing:

```text
Installed kernelspec pawsey-pytorch-alta
```

## 6. Upload the local files

Open a **local Windows PowerShell** and go to this repository:

```powershell
Set-Location E:\ALTA
```

Upload the notebook and datasets:

```powershell
scp .\alta_final1.ipynb .\train.csv .\valid.csv ashovo@setonix.pawsey.org.au:/scratch/pawsey1001/ashovo/nas-empathy/code/ALTA/
```

Upload the batch file too:

```powershell
scp .\train_pawsey.slurm ashovo@setonix.pawsey.org.au:/scratch/pawsey1001/ashovo/nas-empathy/code/ALTA/
```

For a full repository upload, use this carefully. It may upload large files
and overwrite files with the same names on Pawsey:

```powershell
scp -r .\* ashovo@setonix.pawsey.org.au:/scratch/pawsey1001/ashovo/nas-empathy/code/ALTA/
```

Do not upload `.env` files, API keys, passwords, or other secret files.

Check the remote files:

```powershell
ssh ashovo@setonix.pawsey.org.au "ls -lh /scratch/pawsey1001/ashovo/nas-empathy/code/ALTA"
```

## 7. Request a GPU allocation

The login node is not the GPU node. Use Slurm to request a GPU. For notebook
development, request the `gpu-dev` partition:

```bash
salloc -N 1 --gres=gpu:1 --ntasks=1 -A pawsey1001-gpu --partition=gpu-dev --time=04:00:00
```

The `--time` value is the requested wall-clock time. If you write
`--time=00:30:00`, the job will last only 30 minutes. It is not a permanent
30-minute restriction.

The current Setonix scheduling table lists these maximum wall times:

| Partition | Typical use | Maximum duration |
|---|---|---:|
| `gpu-dev` | GPU development and debugging | 4 hours |
| `gpu` | Production GPU jobs | 24 hours |
| `gpu-highmem` | GPU jobs needing more host memory | 48 hours |

The scheduler may make you wait for a free resource. This output means the
allocation is waiting:

```text
salloc: Granted job allocation 12345678
salloc: Waiting for resource configuration
```

Do not type another command until this appears:

```text
salloc: Nodes nidXXXXXX are ready for job
```

The node name, such as `nid002184`, can change every time you request a new
allocation.

## 8. Start JupyterLab manually

After the compute node is ready, run these commands separately on Pawsey.

```bash
module load pytorch/2.7.1-rocm6.3.3
```

```bash
singularity shell -e "$SINGULARITY_CONTAINER"
```

The prompt should become:

```text
Singularity>
```

Inside the container:

```bash
. /software/projects/pawsey1001/ashovo/venvs/nas-empathy/bin/activate
```

Register the kernel if needed:

```bash
/software/projects/pawsey1001/ashovo/venvs/nas-empathy/bin/python -m ipykernel install --user --name pawsey-pytorch-alta --display-name "Python (Pawsey PyTorch/ROCm)"
```

Go to the notebook directory:

```bash
cd /scratch/pawsey1001/ashovo/nas-empathy/code/ALTA
```

Start JupyterLab:

```bash
python -m jupyter lab --no-browser --ip=0.0.0.0 --port=8888
```

The terminal will display a Jupyter URL containing a token. Keep this server
window open. Do not type another command into this window while JupyterLab is
running.

## 9. Create the SSH tunnel from Windows

Open a **new local Windows PowerShell**. Leave the Jupyter server window open.

Replace `nidXXXXXX` with the actual node name from your `salloc` output:

```powershell
ssh -N -L 8888:nidXXXXXX:8888 ashovo@setonix.pawsey.org.au
```

For example, if the node is `nid002184`:

```powershell
ssh -N -L 8888:nid002184:8888 ashovo@setonix.pawsey.org.au
```

Enter the Pawsey password when requested. A blank terminal after successful
login is normal. Keep this tunnel window open.

Open this address in a browser:

```text
http://localhost:8888
```

If Jupyter asks for a token, use the token from the current Jupyter server
window. The local URL normally starts with:

```text
http://127.0.0.1:8888/lab?token=...
```

Do not use an old token from a previous GPU allocation.

## 10. Run `alta_final1.ipynb`

In JupyterLab:

1. Open `alta_final1.ipynb`.
2. Click the kernel name in the upper-right corner.
3. Select `Python (Pawsey PyTorch/ROCm)`.
4. Run cells from top to bottom with **Shift + Enter**.
5. Run the GPU-check cell before running model training.

A successful GPU check should print values similar to:

```text
GPU available: True
GPU: AMD Instinct MI250X
Device: cuda
```

A simple test cell is:

```python
import torch

print("PyTorch:", torch.__version__)
print("ROCm/HIP:", torch.version.hip)
print("GPU available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("Device:", torch.device("cuda"))
```

Then pandas should import normally:

```python
import pandas as pd

train_df = pd.read_csv(TRAIN_PATH)
valid_df = pd.read_csv(VALID_PATH)

print("Train shape:", train_df.shape)
print("Valid shape:", valid_df.shape)
display(train_df.head())
```

Do not use `!pip install pandas` in the notebook. It can use a different Python
than the notebook kernel. Install packages once in the venv and select the
correct kernel.

## 11. Automated launcher

The repository includes:

[start_pawsey_jupyter.py](start_pawsey_jupyter.py)

This local Windows script automates the interactive workflow:

- requests one GPU on Setonix;
- loads the PyTorch/ROCm module;
- starts Singularity;
- activates the venv;
- registers the PyTorch kernel;
- starts JupyterLab;
- detects the allocated node;
- starts the local SSH tunnel in a separate PowerShell window;
- opens `alta_final1.ipynb` in the browser.

The default interactive allocation is one GPU on the `gpu` partition for
24 hours. The exact request is still subject to Pawsey project policy and
resource availability.

The launcher activates the venv and starts Jupyter inside the Pawsey PyTorch
container. This is important because the venv was created from the container's
Python, while the login node also has a separate host Python.

Run it from local PowerShell:

```powershell
Set-Location E:\ALTA
python .\start_pawsey_jupyter.py
```

The script never stores the Pawsey password. OpenSSH may ask for the password
in the main PowerShell window and may ask again in the separate tunnel window.
Type it manually; typed characters remain hidden.

The launcher now enables SSH keepalive messages for both connections. This
helps prevent an idle tunnel from being dropped, but it cannot repair a lost
internet connection when password authentication is used. Run the launcher
from a normal Windows PowerShell/Windows Terminal window and keep that window
open (it may be minimized); closing the launcher releases the interactive
allocation.

Do not run the launcher while another GPU allocation is active. Otherwise a
second allocation may wait in the queue.

If local port 8888 is already in use:

```powershell
python .\start_pawsey_jupyter.py --port 8890
```

The script will use the same alternate port for Jupyter and the tunnel.

For a shorter development allocation:

```powershell
python .\start_pawsey_jupyter.py --partition gpu-dev --time 04:00:00
```

Stop the launcher with `Ctrl+C`. It will close the tunnel and attempt to
release the allocation.

For a run that must continue even when the browser, VS Code, or local computer
is closed, use the batch-job workflow in the next section. An interactive
Jupyter kernel is not a reliable background training service: if the kernel is
killed by GPU/CPU out-of-memory, the current cell stops.

If the launcher prints `Remote Jupyter process ended with exit code 1`, make
sure you are using the current `start_pawsey_jupyter.py` from this repository
and run it again. The terminal should show a Jupyter URL after the line saying
that the allocated node is ready. If it fails again, save the complete terminal
output and inspect the first error printed before the exit-code message.

## 12. Long training with a batch job

Interactive Jupyter sessions are useful for development and debugging. For a
long model training run, use `sbatch`. A batch job continues on Pawsey even if
your browser, VS Code, or local computer is closed.

The existing `train_pawsey.slurm` file currently executes
`alta_v8_3fold.ipynb`. To execute `alta_final1.ipynb`, change:

```text
--execute alta_v8_3fold.ipynb
```

to:

```text
--execute alta_final1.ipynb
```

Upload the changed Slurm file:

```powershell
scp .\train_pawsey.slurm ashovo@setonix.pawsey.org.au:/scratch/pawsey1001/ashovo/nas-empathy/code/ALTA/
```

Submit it from Pawsey:

```bash
ssh ashovo@setonix.pawsey.org.au
sbatch /scratch/pawsey1001/ashovo/nas-empathy/code/ALTA/train_pawsey.slurm
```

Save the job ID printed by `sbatch`. Monitor the job:

```bash
squeue -u ashovo
```

Follow the output log:

```bash
tail -f /scratch/pawsey1001/ashovo/nas-empathy/logs/alta-roberta-JOBID.out
```

Replace `JOBID` with the actual job number. Cancel a job with:

```bash
scancel JOBID
```

The notebook must contain all code needed for non-interactive execution when
it is run with `nbconvert`.

### Recommended: submit a background job from Windows

For training that must continue after closing the browser, VS Code, or the
local computer, use the repository's batch helper instead of interactive
Jupyter:

```powershell
Set-Location E:\ALTA
.\submit_pawsey_batch.ps1 -Notebook alta_final1.ipynb
```

The helper uploads `run_pawsey_batch.slurm` and, when the notebook exists in
the local repository, uploads the notebook too. If the notebook is not local,
it assumes that the named notebook already exists in the remote project
directory. OpenSSH will ask for the Pawsey password; the password is not saved.

The command prints a Slurm job ID. The job runs on the compute node without a
Jupyter browser or SSH tunnel. Check it from a Pawsey shell:

```bash
squeue -j JOBID
tail -f /scratch/pawsey1001/ashovo/nas-empathy/logs/alta-batch-JOBID.out
```

When it finishes, the executed notebook and files written by the notebook are
under:

```text
/software/projects/pawsey1001/ashovo/results/JOBID/
```

Cancel it only when necessary:

```bash
scancel JOBID
```

The batch template requests one GPU and 24 hours. A batch job prevents browser
and tunnel disconnects, but it cannot prevent a notebook kernel from being
killed by GPU/CPU out-of-memory. Reduce the model or memory usage separately
if the log reports OOM.

## 13. Safe API-key usage

Never hard-code an API key in a notebook, Python file, README, screenshot, or
Git repository.

Demo only, not a real key:

PowerShell:

```powershell
$env:DEEPSEEK_API_KEY = "YOUR_API_KEY_HERE"
```

Pawsey/Linux shell:

```bash
export DEEPSEEK_API_KEY='YOUR_API_KEY_HERE'
```

Python:

```python
import os

api_key = os.environ.get("DEEPSEEK_API_KEY")
if not api_key:
    raise RuntimeError("Set DEEPSEEK_API_KEY before running this code")
```

`YOUR_API_KEY_HERE` is only a placeholder and will not work. If a real key is
ever exposed in chat, a screenshot, or a repository, revoke it immediately
and create a new one from the provider dashboard.

## 14. Troubleshooting

### The password prompt appears repeatedly

- Password characters are hidden; this is normal.
- Press Enter after typing the password.
- A repeated `Password:` prompt usually means authentication failed.
- Do not paste HTML entities, a leading space, a backslash, or a demo value.
- The Pawsey SSH password and the Jupyter token are different credentials.

### `Waiting for resource configuration`

The job is waiting in the Slurm queue. Wait for:

```text
Nodes nidXXXXXX are ready for job
```

### `No Kernel`, `Failed to fetch`, or `Error Starting Kernel`

The allocation or Jupyter server probably ended, or the SSH tunnel was
closed. Request a new allocation and start both the Jupyter server and tunnel
again. Use the new node name and new Jupyter token.

### `source: not found`

Use the POSIX-compatible activation command:

```bash
. /software/projects/pawsey1001/ashovo/venvs/nas-empathy/bin/activate
```

### `externally-managed-environment`

The system Python is being used instead of the venv. Activate the venv and
select `Python (Pawsey PyTorch/ROCm)` as the notebook kernel. Do not install
packages with a random system `pip`.

### `No module named pandas`

Register and select the correct kernel:

```bash
/software/projects/pawsey1001/ashovo/venvs/nas-empathy/bin/python -m ipykernel install --user --name pawsey-pytorch-alta --display-name "Python (Pawsey PyTorch/ROCm)"
```

Then restart the notebook kernel and run the cells from the beginning.

### `8888bash` or an invalid port error

Two commands were accidentally joined together. Press Enter after every
command and wait for its output before entering the next command. For example,
do not append `bash` directly after `--port=8888`.

### `Connection refused`

- Confirm that the Jupyter server terminal is still running.
- Confirm that the tunnel uses the current compute node name.
- Confirm that the local and remote port numbers match.
- Try another port, for example `--port 8890` with the automated launcher.

### `Saving failed`

The Jupyter server or tunnel disconnected. Unsaved browser changes may be
lost. Save frequently and keep a local copy of important notebooks and model
files.

## 15. Stop a running GPU job

If you know the job ID, log in to Pawsey and cancel it:

```powershell
ssh ashovo@setonix.pawsey.org.au
```

```bash
scancel JOBID
```

Check the status on Pawsey, not in local Windows PowerShell:

```bash
squeue -j JOBID
```

If the state is `CG`, it means **Completing/Cleaning up**. Wait briefly and
check again. When no job row is returned, the job is fully gone.

After checking:

```bash
exit
```

If you run `squeue` after `exit`, Windows PowerShell will report that the
command is not recognized. That is expected because `squeue` is a Pawsey/Linux
command.

## 16. Close a manual Jupyter session

1. In the Jupyter server terminal, press `Ctrl+C` and confirm shutdown.
2. Leave the container:

   ```bash
   exit
   ```

3. Leave the remote shell:

   ```bash
   exit
   ```

4. In the local tunnel PowerShell, press `Ctrl+C`.
5. If necessary, cancel the Slurm job explicitly with `scancel JOBID`.

Do not close a terminal containing unsaved work before saving the notebook.

## 17. Back up results

Pawsey `/scratch` should not be treated as a backup. Copy important results,
checkpoints, and notebooks to local storage or project storage.

Example from local PowerShell:

```powershell
Set-Location E:\ALTA
scp -r ashovo@setonix.pawsey.org.au:/software/projects/pawsey1001/ashovo/results/JOBID .\results\
```

Replace `JOBID` with the actual job number.

## 18. Official references

- Setup note: https://hasan-rakibul.github.io/pawsey-setonix-for-deep-learning.html
- Pawsey Job Scheduling: https://pawsey.atlassian.net/wiki/spaces/US/pages/51925964
- Pawsey PyTorch: https://pawsey.atlassian.net/wiki/spaces/US/pages/51931230/
- Setonix GPU Slurm examples: https://pawsey.atlassian.net/wiki/spaces/US/pages/51929056/
- Pawsey Remote SSH: https://pawsey.atlassian.net/wiki/spaces/US/pages/51931360/
