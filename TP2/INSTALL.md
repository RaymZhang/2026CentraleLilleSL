# Installation for TP2.1 and TP2.2

You need **Python 3.10 to 3.12** and about 1 GB of disk space. Choose **one** of the three options below.
Everything runs on a laptop CPU; no GPU is needed except for the last part of the bonus of TP2.2.

Files of the TP (keep them in the same folder as the notebooks):

```
TP21_TabularQ_learning.ipynb   tp21_utils.py   data/blackjack_qstar.npz
TP22_DeepQ_learning.ipynb      tp22_utils.py   pretrained/   (bonus)
check_install.py   requirements.txt   requirements-bonus.txt
```

## Option 1: conda (recommended if you already have Anaconda or Miniconda)

```bash
conda create -n rltp python=3.12
conda activate rltp
# PyTorch without GPU support (much smaller download). Skip this line on macOS.
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python check_install.py
```

## Option 2: Python virtual environment (venv)

Linux / macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu   # skip on macOS
pip install -r requirements.txt
python check_install.py
```

Windows (PowerShell):
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python check_install.py
```

`check_install.py` prints the versions of the packages, creates the environments `Blackjack-v1` and
`MountainCar-v0` (with rendering) and runs a tiny PyTorch computation. It must end with
`Everything is OK.`

Then start Jupyter from this folder:
```bash
jupyter lab
```
(or open the notebooks in VS Code and select the interpreter of the `rltp` / `.venv` environment).
If Jupyter does not see your environment, register it: `python -m ipykernel install --user --name rltp`.

## Option 3: Google Colab (nothing to install)

Open the notebook with the "Open in Colab" badge at its top (or File > Open notebook > GitHub on
https://colab.research.google.com). The first cell of each notebook installs the missing packages
and downloads the helper files: just run it.

- For the bonus of TP2.2, select a GPU: *Runtime > Change runtime type > T4 GPU*.
- The free Colab offer (it changes over time, check the Colab FAQ): a T4 GPU when available (not
  guaranteed), about 2 CPU cores and 12 GB of RAM, sessions of at most ~12 h, disconnected after
  ~90 min without activity, limited GPU time per day. **Files are lost when the session ends**:
  download your notebook (File > Download) or save it to Google Drive.

## Bonus of TP2.2

```bash
pip install -r requirements-bonus.txt
python check_install.py --bonus
```

## Common problems

- `ModuleNotFoundError` in the notebook although `check_install.py` works: the notebook uses another
  Python. Select the kernel of your environment (top right in Jupyter / VS Code).
- `pygame` fails to install: update pip (`pip install --upgrade pip`) and use Python 3.10–3.12.
- `gymnasium` older than 1.0 (e.g. an old environment from another course): create a new environment.
- Plots look strange (LaTeX errors, huge fonts): the notebooks call `set_plot_style()`, which resets
  matplotlib to its defaults, so this should not happen; otherwise restart the kernel.
