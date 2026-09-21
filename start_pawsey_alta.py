"""Start a generic Pawsey JupyterLab session for the ALTA project.

This launcher opens the ALTA project directory, not a particular notebook.
Use --gpus to request a different number of GPUs.
"""

import os

import start_pawsey_jupyter_2gpu as launcher


launcher.GPU_COUNT = int(os.getenv("PAWSEY_GPUS", "2"))
launcher.DEFAULT_NOTEBOOK = ""
launcher.DEFAULT_PORT = 8892


if __name__ == "__main__":
    launcher.main()
