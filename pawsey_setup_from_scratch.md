# Pawsey Setonix Setup from Scratch

This guide is for a new Pawsey user who wants to run a GPU-based Python/Jupyter project on Setonix from a Windows computer.

The commands use placeholders. Replace these values before running anything:

```text
PAWSEY_USERNAME   = your Pawsey username
PAWSEY_PROJECT    = the project/allocation code given by Pawsey
REMOTE_DIR        = /scratch/PAWSEY_PROJECT/PAWSEY_USERNAME/ALTA
NOTEBOOK          = alta_final1.ipynb
```

Do not copy a password, API key, Jupyter token, or private SSH key into this file or into GitHub.

---

## 0. Important: who does what?

Pawsey account and project allocation are not created by a terminal command.

- The project owner/Lead CI applies for or manages the Pawsey project.
- The Lead CI adds project members using their email addresses.
- Each person accepts their own invitation and creates/activates their own Pawsey account.
- Never share one Pawsey account or password between people.

If the project already exists, ask the project owner to invite the new user. A new allocation application is normally not needed just to join an existing project.

Official references:

- [Pawsey allocation schemes and eligibility](https://pawsey.atlassian.net/wiki/spaces/US/pages/51931332)
- [Pawsey allocation results and administration](https://pawsey.atlassian.net/wiki/spaces/US/pages/51925874/Allocation%2BResults%2Band%2BAdministration)
- [Pawsey data applications](https://pawsey.atlassian.net/wiki/spaces/US/pages/799801350/Data%2BApplications)

## 1. Project owner/Lead CI: create or obtain the project

### If this is a new project

1. Open the Pawsey Application Portal.
2. Sign in using the available institutional login method, such as AAF, or use the alternative signup method if AAF is unavailable.
3. Submit the project/allocation application with the required project description, users, resources, software, and expected GPU/storage needs.
4. Wait for the allocation decision and project invitation/creation email.
5. Accept the project invitation and note the exact project code.

### If the project already exists

1. Ask the project owner/Lead CI to add the new user's email address to the project.
2. The new user accepts the invitation from Pawsey.
3. The new user creates or activates their own Pawsey account.
4. Wait until the user is added to the project group and the allocation becomes visible on Setonix.

The exact project code must be used in Slurm commands. Do not guess it. GPU jobs commonly use the GPU account form:

```text
PAWSEY_PROJECT-gpu
```

## 2. New user: finish the account setup

1. Open the account/project invitation email.
2. Follow the activation link.
3. Set a strong password and enable any requested security steps.
4. Confirm the Pawsey username.
5. Keep the username and password private.

On Windows, use either:

- Windows PowerShell, or
- the VS Code integrated PowerShell terminal.

Both are local terminals. Do not type these commands into a Jupyter notebook cell.

## 3. Test SSH login from Windows

Open PowerShell and run:

```powershell
ssh PAWSEY_USERNAME@setonix.pawsey.org.au
```

At the password prompt, type the Pawsey password and press Enter. The password will not appear while typing; this is normal.

After login, verify the session:

```bash
whoami
hostname
echo "$PAWSEY_PROJECT"
pwd
```

The login node is for file management, compiling, and submitting jobs. Heavy GPU training should run through Slurm on a compute node.

Official references:

- [How to log into Setonix](https://pawsey.atlassian.net/wiki/spaces/US/pages/51926034/How%2Bto%2Blog%2Binto%2BSetonix)
- [Connecting to a Pawsey supercomputer](https://pawsey.atlassian.net/wiki/spaces/US/pages/51925858/Connecting%2Bto%2Ba%2BSupercomputer)

## 4. Create a project directory on Setonix

Run this after SSH login. Replace the project code and username first:

```bash
export PROJECT_CODE="PAWSEY_PROJECT"
export USER_CODE="PAWSEY_USERNAME"
export REMOTE_DIR="/scratch/${PROJECT_CODE}/${USER_CODE}/ALTA"

mkdir -p "${REMOTE_DIR}/code"
mkdir -p "${REMOTE_DIR}/logs"
mkdir -p "${REMOTE_DIR}/results"

cd "${REMOTE_DIR}/code"
pwd
```

Scratch storage is temporary. Copy important outputs to a backed-up location before the project ends.

## 5. Upload the project from Windows

Open a second local PowerShell window. Go to the local project folder:

```powershell
cd E:\ALTA
```

Upload the notebook and CSV files. Replace the placeholders:

```powershell
scp .\alta_final1.ipynb `
    .\train.csv `
    .\valid.csv `
    PAWSEY_USERNAME@setonix.pawsey.org.au:/scratch/PAWSEY_PROJECT/PAWSEY_USERNAME/ALTA/code/
```

To upload a Python or Slurm file:

```powershell
scp .\run_pawsey_batch.slurm `
    PAWSEY_USERNAME@setonix.pawsey.org.au:/scratch/PAWSEY_PROJECT/PAWSEY_USERNAME/ALTA/code/
```

Enter the password only at the SSH prompt. Never put it inside a command or script.

## 6. Load the Pawsey PyTorch/ROCm software stack

SSH into Setonix again if necessary and run:

```bash
module load pytorch/2.7.1-rocm6.3.3
module list
python --version
echo "$SINGULARITY_CONTAINER"
```

Use the software stack and virtual environment approved for the project. Do not install packages into the system Python.

If the project already provides a virtual environment, activate it using its exact path, for example:

```bash
source /software/projects/PAWSEY_PROJECT/PAWSEY_USERNAME/venvs/ENV_NAME/bin/activate
python -c "import torch; print(torch.__version__)"
```

The environment path is project-specific. Ask the project owner if `ENV_NAME` is unknown.

## 7. Test a GPU allocation before using Jupyter

From the Setonix login shell, request a short interactive GPU job:

```bash
salloc -N 1 --gres=gpu:1 --ntasks=1 \
  --account=PAWSEY_PROJECT-gpu \
  --partition=gpu \
  --time=00:30:00
```

Wait until Slurm prints that a node is ready. Then run:

```bash
module load pytorch/2.7.1-rocm6.3.3
python - <<'PY'
import torch
print("PyTorch:", torch.__version__)
print("GPU available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
```

When the test is finished:

```bash
exit
```

Do not request CPU cores separately with a GPU allocation unless Pawsey's partition policy allows it. Some configurations automatically assign CPU cores per GPU.

## 8. Recommended method: run the notebook as a batch job

Batch jobs are better for long training because they do not depend on an open browser or an interactive SSH session.

From the remote project directory:

```bash
cd /scratch/PAWSEY_PROJECT/PAWSEY_USERNAME/ALTA/code
sbatch run_pawsey_batch.slurm
```

Save the job ID printed by Slurm. Check the job:

```bash
squeue -j JOB_ID
squeue -u "$USER"
```

View the output log:

```bash
tail -f /scratch/PAWSEY_PROJECT/PAWSEY_USERNAME/ALTA/logs/alta-batch-JOB_ID.out
```

Cancel only the correct job:

```bash
scancel JOB_ID
```

When the job finishes, list the results:

```bash
find /scratch/PAWSEY_PROJECT/PAWSEY_USERNAME/ALTA/results -maxdepth 2 -type f
```

Download a result to Windows:

```powershell
scp -r PAWSEY_USERNAME@setonix.pawsey.org.au:/scratch/PAWSEY_PROJECT/PAWSEY_USERNAME/ALTA/results/JOB_ID E:\ALTA\results\
```

## 9. Optional method: start JupyterLab interactively

Use this only for debugging or short experiments.

Request a GPU allocation, then run inside the allocated session:

```bash
module load pytorch/2.7.1-rocm6.3.3
cd /scratch/PAWSEY_PROJECT/PAWSEY_USERNAME/ALTA/code
python -m jupyter lab --no-browser --ip=0.0.0.0 --port=8888
```

Keep the terminal running. Copy the URL and token printed by Jupyter. A local SSH tunnel is required to open it in the Windows browser:

```powershell
ssh -N -L 8888:COMPUTE_NODE:8888 PAWSEY_USERNAME@setonix.pawsey.org.au
```

Replace `COMPUTE_NODE` with the allocated node name. Then open the printed `127.0.0.1:8888` URL in the browser.

If the browser says `127.0.0.1 refused to connect`, the SSH tunnel, remote Jupyter process, or GPU allocation has stopped. Check all three before refreshing.

For long training, use the batch method instead.

## 10. Using VS Code

The simplest safe workflow is:

1. Use PowerShell to start/monitor the Pawsey job.
2. Use VS Code locally to edit the notebook and scripts.
3. Upload changed files with `scp`.
4. Run the notebook using `sbatch`.
5. Download results with `scp`.

VS Code Remote-SSH can be used by experienced users, but it is not required for the batch workflow.

## 11. Git/GitHub tracking

Git tracking can be done on Setonix, but never commit credentials, passwords, SSH private keys, Jupyter tokens, or large model/checkpoint files.

Example:

```bash
cd /scratch/PAWSEY_PROJECT/PAWSEY_USERNAME/ALTA/code
git init
git add README.md '*.py' '*.slurm'
git commit -m "Initial Pawsey training setup"
```

For GitHub access, use an SSH key or a fine-grained token stored securely. Do not paste a real token into a notebook or README.

## 12. Troubleshooting checklist

### `Permission denied` or login fails

- Confirm the Pawsey username, not the email address, is being used.
- Confirm the account invitation was accepted.
- Confirm the user was added to the active project.
- Ask the Lead CI or Pawsey support to check the account.

### `salloc` is rejected

- Confirm the exact project code.
- For GPU, use the correct GPU account, usually `PAWSEY_PROJECT-gpu`.
- Do not request a CPU resource combination that conflicts with the GPU policy.
- Check the allowed partition and maximum wall time.

### Jupyter connection closes

- An interactive allocation may have expired.
- The SSH tunnel may have closed.
- The Jupyter process may have stopped.
- The compute node may have been released.

Use Slurm batch execution for long jobs.

### Kernel dies or restarts

- Reduce batch size.
- Reduce sequence length or image size.
- Use gradient accumulation.
- Delete unused model objects and call the appropriate cache cleanup.
- Check the Slurm output for an out-of-memory or GPU-memory message.

### The notebook saves with “Failed to fetch”

The browser lost connection to Jupyter. Save a local copy before starting a long run and use batch execution so the training does not depend on browser connectivity.

## 13. Final pre-flight checklist

- [ ] Pawsey account is active.
- [ ] User is a member of the correct project.
- [ ] Exact project code is known.
- [ ] SSH login works.
- [ ] `module load` works.
- [ ] A short GPU test works.
- [ ] Notebook and data files are uploaded.
- [ ] `run_pawsey_batch.slurm` was checked for the correct paths.
- [ ] Job ID was saved.
- [ ] Log and result directories are known.
- [ ] No password, API key, or Jupyter token is committed to Git.
