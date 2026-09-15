# ALTA on Pawsey Setonix: beginner tutorial

এই guide-টি একদম শুরু থেকে দেখাবে কীভাবে Windows computer থেকে Pawsey
Setonix-এর AMD GPU ব্যবহার করে `alta_final1.ipynb`-এ PyTorch model চালাতে হয়।

এই repository-র জন্য ব্যবহার করা গুরুত্বপূর্ণ তথ্য:

```text
Pawsey username: ashovo
Pawsey host:     setonix.pawsey.org.au
Project code:    pawsey1001
GPU account:     pawsey1001-gpu
Remote project:  /scratch/pawsey1001/ashovo/nas-empathy/code/ALTA
Virtual env:     /software/projects/pawsey1001/ashovo/venvs/nas-empathy
```

শুধু documentation-এর demo placeholder (এগুলো real নয়, কাজ করবে না):

```text
Demo password: DEMO_PASSWORD_DO_NOT_USE
Demo API key:  DEMO_API_KEY_DO_NOT_USE
```

`DEMO_PASSWORD_DO_NOT_USE` বা `YOUR_API_KEY_HERE` কখনো real password/API key
দিয়ে এই file-এ replace করবে না। Password SSH prompt-এ টাইপ করতে হবে।

## 1. Pawsey account এবং research-team invitation

প্রথমে Pawsey-এর invitation email খুলবে। Email-এ সাধারণত `Accept Invite`
button থাকে।

1. `Accept Invite` চাপো।
2. Pawsey account না থাকলে নতুন account তৈরি করো; account থাকলে sign in করো।
3. Email verification সম্পন্ন করো।
4. Invitation-এ দেওয়া research team/project code ব্যবহার করে team-এ join করো।
5. Pawsey username হিসেবে এই tutorial-এ `ashovo` ব্যবহার করা হয়েছে। তোমার
   portal-এ অন্য username দেখালে নিচের command-গুলোতে `ashovo` বদলাবে।

Invitation link কাজ না করলে অথবা invite expire হয়ে গেলে Pawsey support-এ
যোগাযোগ করতে হবে। Password কাউকে email/chat/screenshot-এ পাঠাবে না।

এই project-এর invitation screenshot-এ দেখা project code ছিল `pawsey1001` এবং
project title ছিল `Neural architecture search to detect empathy in videos`।

## 2. Windows PowerShell কী?

PowerShell হলো Windows-এর command window। দুইভাবে ব্যবহার করা যায়:

- Start menu থেকে **Windows PowerShell** বা **Windows Terminal** খুলে;
- VS Code-এর **Terminal > New Terminal** খুলে।

এই guide-এ standalone Windows PowerShell ব্যবহার করা হয়েছে, কারণ এতে SSH
window আলাদা থাকে।

Local Windows prompt দেখতে এমন হয়:

```text
PS C:\Users\YourName>
```

Pawsey-তে login করার পর remote prompt দেখতে এমন হয়:

```text
ashovo@setonix-02:~>
```

`Password:` prompt-এ password টাইপ করার সময় কোনো character দেখা যাবে না। এটি
স্বাভাবিক; টাইপ করে Enter চাপবে।

## 3. Windows-এ SSH আছে কি না পরীক্ষা

Local PowerShell-এ চালাও:

```powershell
ssh -V
Get-Command scp
```

Version দেখালে SSH ready। `ssh is not recognized` দেখালে Windows-এর
**OpenSSH Client** install/enable করতে হবে। সাধারণত Windows 10/11-এ এটি
আগেই থাকে।

## 4. প্রথমবার Pawsey login পরীক্ষা

Local PowerShell-এ চালাও:

```powershell
ssh ashovo@setonix.pawsey.org.au
```

প্রথমবার host-key confirmation চাইলে `yes` লিখে Enter দাও। এরপর password দাও।
সফল হলে এই ধরনের prompt আসবে:

```text
ashovo@setonix-02:~>
```

Remote session থেকে বের হতে:

```bash
exit
```

## 5. একবারের environment setup

এই ধাপগুলো একবার করলেই হবে। আবার login করে remote prompt এলে নিচের command
গুলো একবারে একটি করে চালাও। একটি command শেষ হওয়ার আগে পরেরটি লিখবে না।

### 5.1 Remote folders তৈরি

```bash
mkdir -p /software/projects/pawsey1001/ashovo/venvs
mkdir -p /software/projects/pawsey1001/ashovo/results
mkdir -p /scratch/pawsey1001/ashovo/nas-empathy/code/ALTA
mkdir -p /scratch/pawsey1001/ashovo/nas-empathy/data
mkdir -p /scratch/pawsey1001/ashovo/nas-empathy/checkpoints
mkdir -p /scratch/pawsey1001/ashovo/nas-empathy/logs
```

### 5.2 Pawsey PyTorch/ROCm module load

```bash
module load pytorch/2.7.1-rocm6.3.3
```

Setonix-এ AMD GPU ব্যবহার হয়, তাই NVIDIA CUDA install করতে হবে না। PyTorch-এর
ভিতরে GPU API হিসেবে `torch.cuda` দেখা গেলেও backend হলো AMD ROCm/HIP।

### 5.3 Virtual environment তৈরি

যদি environment আগে তৈরি করা না থাকে:

```bash
python3 -m venv --system-site-packages /software/projects/pawsey1001/ashovo/venvs/nas-empathy
```

তারপর environment activate করো:

```bash
. /software/projects/pawsey1001/ashovo/venvs/nas-empathy/bin/activate
```

Prompt-এর শুরুতে `(nas-empathy)` দেখা উচিত। এখানে `source` কাজ না করলে dot
(`.`) command-টি ব্যবহার করবে; container-এর `/bin/sh`-এ `source` নাও থাকতে
পারে।

### 5.4 Python packages install

Environment active থাকা অবস্থায় চালাও:

```bash
python -m pip install --upgrade pip
python -m pip install --no-cache-dir \
  numpy==1.26.4 pandas scikit-learn opencv-python-headless \
  transformers optuna einops tensorboard tqdm av ipykernel
```

`externally-managed-environment` error এলে বুঝবে environment activate করা
হয়নি। আগে আবার এই command দাও:

```bash
. /software/projects/pawsey1001/ashovo/venvs/nas-empathy/bin/activate
```

### 5.5 PyTorch Jupyter kernel register

```bash
/software/projects/pawsey1001/ashovo/venvs/nas-empathy/bin/python -m ipykernel install --user --name pawsey-pytorch-alta --display-name "Python (Pawsey PyTorch/ROCm)"
```

## 6. Local files Pawsey-তে upload

Local PowerShell-এ repository folder-এ যাও:

```powershell
Set-Location E:\ALTA
```

Notebook এবং dataset upload করো:

```powershell
scp .\alta_final1.ipynb .\train.csv .\valid.csv ashovo@setonix.pawsey.org.au:/scratch/pawsey1001/ashovo/nas-empathy/code/ALTA/
```

Slurm training file-ও upload করতে চাইলে:

```powershell
scp .\train_pawsey.slurm ashovo@setonix.pawsey.org.au:/scratch/pawsey1001/ashovo/nas-empathy/code/ALTA/
```

পুরো repository upload করার আগে বড় checkpoint, `.git`, `__pycache__` এবং
secret file বাদ দেওয়া ভালো। প্রয়োজন হলে পুরো folder upload:

```powershell
scp -r .\* ashovo@setonix.pawsey.org.au:/scratch/pawsey1001/ashovo/nas-empathy/code/ALTA/
```

Remote-এ upload হয়েছে কি না পরীক্ষা:

```powershell
ssh ashovo@setonix.pawsey.org.au "ls -lh /scratch/pawsey1001/ashovo/nas-empathy/code/ALTA"
```

## 7. GPU allocation-এর ধারণা

Login node-এ সাধারণত GPU পাওয়া যায় না। GPU চাইতে Slurm allocation নিতে হয়।

Notebook/debug কাজের জন্য `gpu-dev` ব্যবহার করা যায়। এই guide-এ ৪ ঘণ্টা চাওয়া
হয়েছে:

```bash
salloc -N 1 --gres=gpu:1 --ntasks=1 -A pawsey1001-gpu --partition=gpu-dev --time=04:00:00
```

`--time=00:30:00` লিখলে মাত্র ৩০ মিনিট পাওয়া যাবে; এটি fixed ৩০ মিনিট নয়,
command-এ চাওয়া wall time। Pawsey-এর বর্তমান Setonix table অনুযায়ী `gpu-dev`
সর্বোচ্চ ৪ ঘণ্টা, `gpu` production partition সর্বোচ্চ ২৪ ঘণ্টা এবং
`gpu-highmem` সর্বোচ্চ ৪৮ ঘণ্টা পর্যন্ত হতে পারে।

`salloc` চালানোর পর এমন output আসা পর্যন্ত অপেক্ষা করবে:

```text
salloc: Granted job allocation 12345678
salloc: Waiting for resource configuration
salloc: Nodes nidXXXXXX are ready for job
```

`Waiting for resource configuration` অবস্থায় কিছু টাইপ করবে না। `nidXXXXXX`
হলো বর্তমান compute node; প্রতিবার নতুন allocation-এ এটি বদলাতে পারে।

## 8. Manual JupyterLab setup

`Nodes ... are ready for job` আসার পর remote prompt-এ একবারে একটি করে চালাও:

```bash
module load pytorch/2.7.1-rocm6.3.3
```

```bash
singularity shell -e "$SINGULARITY_CONTAINER"
```

এখন prompt হবে:

```text
Singularity>
```

Container-এর ভিতরে:

```bash
. /software/projects/pawsey1001/ashovo/venvs/nas-empathy/bin/activate
```

```bash
/software/projects/pawsey1001/ashovo/venvs/nas-empathy/bin/python -m ipykernel install --user --name pawsey-pytorch-alta --display-name "Python (Pawsey PyTorch/ROCm)"
```

```bash
cd /scratch/pawsey1001/ashovo/nas-empathy/code/ALTA
```

```bash
python -m jupyter lab --no-browser --ip=0.0.0.0 --port=8888
```

Jupyter server চালু হলে terminal-এ URL/token দেখাবে। এই server PowerShell
window বন্ধ করবে না।

## 9. Windows SSH tunnel

Jupyter server চালু থাকা অবস্থায় নতুন Windows PowerShell tab/window খুলো।
পুরনো server window-এ কোনো command দেবে না।

`nidXXXXXX`-এর জায়গায় allocation output-এ পাওয়া আসল node name বসাও:

```powershell
ssh -N -L 8888:nidXXXXXX:8888 ashovo@setonix.pawsey.org.au
```

Password দিলে character দেখা যাবে না। Tunnel সফল হলে window ফাঁকা থাকবে; এটি
বন্ধ করবে না।

Browser-এ খুলো:

```text
http://localhost:8888
```

Token চাইলে Jupyter server terminal-এর `http://127.0.0.1:8888/lab?token=...`
URL-টি ব্যবহার করো। `nidXXXXXX` URL-এর বদলে local browser-এ
`127.0.0.1` বা `localhost` ব্যবহার করতে হবে।

## 10. `alta_final1.ipynb` চালানো

JupyterLab-এ:

1. `alta_final1.ipynb` খুলবে।
2. উপরের ডানদিকে kernel menu-তে click করবে।
3. `Python (Pawsey PyTorch/ROCm)` নির্বাচন করবে।
4. প্রথম cell থেকে নিচের দিকে একে একে `Shift + Enter` চাপবে।
5. শুরুতেই `Run All` না দিয়ে প্রথমে GPU check করবে।

GPU check cell-এর একটি ছোট test:

```python
import torch

print("PyTorch:", torch.__version__)
print("ROCm/HIP:", torch.version.hip)
print("GPU available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("Device:", torch.device("cuda"))
```

Expected output:

```text
GPU available: True
GPU: AMD Instinct MI250X
Device: cuda
```

Dataset load করার সময় সাধারণত:

```python
import pandas as pd

train_df = pd.read_csv(TRAIN_PATH)
valid_df = pd.read_csv(VALID_PATH)

print(train_df.shape)
print(valid_df.shape)
```

Notebook-এর ভিতরে `!pip install pandas` ব্যবহার করবে না। এতে notebook kernel
এবং shell-এর Python আলাদা হয়ে যেতে পারে। Correct kernel select করলে venv-এর
pandas সরাসরি import হবে।

## 11. Automated launcher

এই repository-তে [start_pawsey_jupyter.py](start_pawsey_jupyter.py) আছে। এটি
manual ধাপগুলোর বেশিরভাগ automatically করবে:

- SSH connection শুরু করবে;
- ৪ ঘণ্টার `gpu-dev` allocation চাইবে;
- ROCm/PyTorch module load করবে;
- Singularity container-এ venv ব্যবহার করবে;
- correct Jupyter kernel register করবে;
- নতুন compute node detect করবে;
- SSH tunnel খুলবে;
- tokenসহ `alta_final1.ipynb` browser-এ খুলবে।

বর্তমান manual GPU allocation active থাকা অবস্থায় launcher চালাবে না; এতে
আরেকটি allocation queue-তে চলে যেতে পারে। Manual session শেষ হওয়ার পর local
PowerShell থেকে চালাও:

```powershell
Set-Location E:\ALTA
python .\start_pawsey_jupyter.py
```

Script password save করে না। SSH password prompt এলে নিজে টাইপ করবে। Server
এবং tunnel-এর জন্য password দুইবার চাইতে পারে।

Local port `8888` আগে থেকে ব্যবহৃত হলে:

```powershell
python .\start_pawsey_jupyter.py --port 8890
```

দীর্ঘ production allocation চাইলে, project policy এবং queue availability
মেনে:

```powershell
python .\start_pawsey_jupyter.py --partition gpu --time 12:00:00
```

Launcher বন্ধ করতে script window-তে `Ctrl+C` চাপবে। এতে tunnel বন্ধ হয়ে
allocation release হওয়ার কথা।

## 12. Long model training: batch job

Jupyter interactive session debugging-এর জন্য ভালো। দীর্ঘ training-এর জন্য
`sbatch` batch job ব্যবহার করা ভালো; এতে browser বা local computer বন্ধ হলেও
job চলতে থাকে। এই repository-তে `train_pawsey.slurm` একটি example আছে।

বর্তমান Slurm file-টি `alta_v8_3fold.ipynb` execute করার জন্য তৈরি।
`alta_final1.ipynb` চালাতে চাইলে file-এর এই অংশটি বদলাও:

```text
--execute alta_v8_3fold.ipynb
```

করো:

```text
--execute alta_final1.ipynb
```

তারপর local PowerShell থেকে upload:

```powershell
scp .\train_pawsey.slurm ashovo@setonix.pawsey.org.au:/scratch/pawsey1001/ashovo/nas-empathy/code/ALTA/
```

Remote login করে job submit:

```bash
ssh ashovo@setonix.pawsey.org.au
sbatch /scratch/pawsey1001/ashovo/nas-empathy/code/ALTA/train_pawsey.slurm
```

Output-এ পাওয়া `JOBID` save করে রাখবে। Job দেখা:

```bash
squeue -u ashovo
```

Log দেখা:

```bash
tail -f /scratch/pawsey1001/ashovo/nas-empathy/logs/alta-roberta-JOBID.out
```

`JOBID`-এর জায়গায় আসল number বসাবে। Job cancel:

```bash
scancel JOBID
```

Batch job-এর output/checkpoint file শেষ হলে local computer-এ copy করে রাখবে।

## 13. API key ব্যবহার করলে নিরাপদ পদ্ধতি

API key README, notebook, `.py` file, screenshot বা GitHub-এ লিখবে না। Demo
example:

PowerShell:

```powershell
$env:DEEPSEEK_API_KEY = "YOUR_API_KEY_HERE"
```

Linux/Pawsey shell:

```bash
export DEEPSEEK_API_KEY='YOUR_API_KEY_HERE'
```

Python code:

```python
import os

api_key = os.environ.get("DEEPSEEK_API_KEY")
if not api_key:
    raise RuntimeError("Set DEEPSEEK_API_KEY before running this code")
```

`YOUR_API_KEY_HERE` শুধু demo placeholder; এটি কাজ করবে না। আসল key আলাদা
secret manager বা environment variable-এ রাখবে। কোনো real key chat/screenshot-এ
দেখালে সঙ্গে সঙ্গে provider dashboard থেকে revoke করে নতুন key তৈরি করবে।

## 14. Common problems এবং সমাধান

### Password বারবার চাইছে

- Password টাইপ করার সময় character দেখা যায় না।
- Password দিয়ে Enter চাপার পরও `Password:` আবার এলে authentication হয়নি।
- Password-এর আগে/পরে space, backslash বা HTML text paste করবে না।
- Pawsey login password এবং Jupyter token এক জিনিস নয়।

### `Waiting for resource configuration`

এটি queue-তে অপেক্ষা করা। কিছু টাইপ না করে `Nodes ... are ready for job`
আসা পর্যন্ত অপেক্ষা করো।

### `No Kernel`, `Failed to fetch`, `Error Starting Kernel`

সাধারণত GPU allocation শেষ হয়ে গেছে অথবা SSH tunnel বন্ধ হয়েছে। নতুন
allocation নিয়ে Jupyter server এবং tunnel দুটোই নতুন করে চালাতে হবে। পুরনো
node name ব্যবহার করবে না।

### `source: not found`

Container shell-এ `source` না থাকলে:

```bash
. /software/projects/pawsey1001/ashovo/venvs/nas-empathy/bin/activate
```

### `externally-managed-environment`

System Python-এ package install করার চেষ্টা হয়েছে। Correct kernel
`Python (Pawsey PyTorch/ROCm)` select করো এবং venv-এর বাইরে `pip` চালিও না।

### `No module named pandas`

উপরের kernel select করো। Notebook-এর ভিতরে `!pip install pandas` না দিয়ে
correct venv kernel ব্যবহার করো। Manual setup হলে আবার kernel register করো:

```bash
/software/projects/pawsey1001/ashovo/venvs/nas-empathy/bin/python -m ipykernel install --user --name pawsey-pytorch-alta --display-name "Python (Pawsey PyTorch/ROCm)"
```

### `8888bash` বা port invalid error

দুটি command একসঙ্গে paste হয়ে গেছে। প্রতিটি command-এর পর Enter দিয়ে output
আসা পর্যন্ত অপেক্ষা করো।

### `Connection refused` বা browser খুলছে না

- Jupyter server window এখনও চলছে কি না দেখো।
- Tunnel command-এ current allocation-এর node name ব্যবহার করো।
- Local port busy হলে launcher-এ `--port 8890` ব্যবহার করো।
- Tunnel window বন্ধ করবে না।

### `Saving failed`

Jupyter server বা tunnel disconnect করেছে। Reconnect করার আগে unsaved code
হারিয়ে যেতে পারে। Notebook ঘন ঘন save করো এবং গুরুত্বপূর্ণ file local
computer-এ backup রাখো।

## 15. Session বন্ধ করার নিয়ম

### Automated launcher ব্যবহার করলে

Launcher window-তে:

```text
Ctrl+C
```

চাপো এবং cleanup শেষ হওয়া পর্যন্ত অপেক্ষা করো।

### Manual setup হলে

1. Jupyter server window-তে `Ctrl+C` চাপো।
2. Server stop confirmation এলে `y`/Enter দাও।
3. Container থেকে বের হও:

   ```bash
   exit
   ```

4. Remote compute shell থেকে বের হও:

   ```bash
   exit
   ```

5. Tunnel PowerShell window-তে `Ctrl+C` চাপো।

Job এখনও চললে remote login node-এ:

```bash
scancel JOBID
```

`/scratch`-এর data backed up ধরে নেবে না। Code, model checkpoint এবং result
অবশ্যই local computer বা project storage-এ copy করে রাখবে।

## 16. Remote result local computer-এ download

Local PowerShell-এ example:

```powershell
Set-Location E:\ALTA
scp -r ashovo@setonix.pawsey.org.au:/software/projects/pawsey1001/ashovo/results/JOBID .\results\
```

`JOBID`-এর জায়গায় actual job number বসাবে।

## 17. Useful official links

- User-provided setup note: https://hasan-rakibul.github.io/pawsey-setonix-for-deep-learning.html
- Pawsey Job Scheduling: https://pawsey.atlassian.net/wiki/spaces/US/pages/51925964
- Pawsey PyTorch: https://pawsey.atlassian.net/wiki/spaces/US/pages/51931230/
- Setonix GPU Slurm examples: https://pawsey.atlassian.net/wiki/spaces/US/pages/51929056/
- Remote SSH: https://pawsey.atlassian.net/wiki/spaces/US/pages/51931360/
