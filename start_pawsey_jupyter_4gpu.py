"""Start a four-GPU Pawsey JupyterLab session.

This wrapper reuses the tested two-GPU launcher but requests four GPUs and
opens the four-GPU Qwen notebook on a separate local port.
"""

import start_pawsey_jupyter_2gpu as launcher


launcher.GPU_COUNT = 4
launcher.DEFAULT_NOTEBOOK = (
    "c:\Users\Shuvo\Downloads\alta_v25_bigjump_sourceaware_qwenteacher.ipynb"
)
launcher.DEFAULT_PORT = 8891


if __name__ == "__main__":
    launcher.main()