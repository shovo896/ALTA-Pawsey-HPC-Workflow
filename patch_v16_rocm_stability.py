from __future__ import annotations

import copy
import json
from pathlib import Path


SOURCE = Path(r"C:\Users\Shuvo\Downloads\alta_v16_MANDATORY_QWEN_pawsey.ipynb")
TARGET = Path(r"C:\Users\Shuvo\Downloads\alta_v16_MANDATORY_QWEN_pawsey_fixed.ipynb")


def set_source(cell: dict, text: str) -> None:
    cell["source"] = text.strip("\n").splitlines(keepends=True)
    cell["execution_count"] = None
    cell["outputs"] = []


nb = copy.deepcopy(json.loads(SOURCE.read_text(encoding="utf-8")))

cell2 = "".join(nb["cells"][2]["source"])
cell2 = cell2.replace(
    'DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")\n'
    'AMP_ENABLED = torch.cuda.is_available()\n',
    '''DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ROCm/AMD FP16 can overflow during DeBERTa backpropagation on this workload.
# Use stable FP32 on ROCm; keep FP16 AMP only for CUDA environments.
IS_ROCM = bool(torch.version.hip)
AMP_ENABLED = torch.cuda.is_available() and not IS_ROCM
AMP_DTYPE = torch.float16
''',
)
cell2 = cell2.replace(
    'print("ROCm/HIP:", torch.version.hip)\n',
    'print("ROCm/HIP:", torch.version.hip)\nprint("AMP enabled:", AMP_ENABLED)\n',
)
set_source(nb["cells"][2], cell2)

cell11 = "".join(nb["cells"][11]["source"])
cell11 = cell11.replace(
    '''def amp_context():
    if torch.cuda.is_available():
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()
''',
    '''def amp_context():
    if AMP_ENABLED:
        return torch.autocast(device_type="cuda", dtype=AMP_DTYPE)
    return nullcontext()
''',
)
cell11 = cell11.replace(
    '''            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss seed={seed} fold={fold_num} epoch={epoch+1} step={step}"
                )

            scaler.scale(loss).backward()
''',
    '''            if not torch.isfinite(loss):
                print(
                    f"Skipping non-finite loss: seed={seed} fold={fold_num} "
                    f"epoch={epoch+1} step={step}"
                )
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()
''',
)
cell11 = cell11.replace(
    '''                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(grad_norm):
                    raise RuntimeError("Non-finite gradient norm.")
                scaler.step(optimizer)
                scaler.update()
''',
    '''                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(grad_norm):
                    print(
                        f"Skipping non-finite gradients: seed={seed} fold={fold_num} "
                        f"epoch={epoch+1} step={step}"
                    )
                    optimizer.zero_grad(set_to_none=True)
                    if scaler.is_enabled():
                        scaler.update(max(scaler.get_scale() / 2.0, 1.0))
                    continue
                scaler.step(optimizer)
                scaler.update()
''',
)
set_source(nb["cells"][11], cell11)

nb["metadata"]["description"] = (
    "Pawsey ROCm-stable version: FP32 on ROCm and recovery from non-finite batches."
)
TARGET.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(TARGET)
