# Pawsey 4-GPU Qwen session

This setup requests four GPUs and opens the V17 Qwen 14B notebook on local
port `8891`.

## Run from Windows PowerShell

```powershell
cd E:\ALTA
python -u .\start_pawsey_jupyter_4gpu.py
```

Enter the Pawsey password when OpenSSH asks for it. Keep the launcher and
tunnel windows open while using JupyterLab.

## Required remote notebook

Upload this notebook to the Pawsey project directory before starting:

`alta_v17_pawsey_qwen14b_sarcasm_optimizer_4gpu.ipynb`

The notebook uses `device_map="auto"` and reserves up to 58 GiB on each of
four visible GPUs for local Qwen 14B loading.

## Verify the allocation

Run this in a notebook cell:

```python
import torch
print("GPUs:", torch.cuda.device_count())
print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
```

The result must show `GPUs: 4`. If Slurm rejects `--gres=gpu:4`, the account
or partition does not allow four GPUs; save the exact error message.

Four GPUs provide more memory for the local Qwen model. Existing DeBERTa
training code that calls `.to("cuda")` still runs on one GPU unless it is
explicitly converted to distributed training.
