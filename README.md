# GWToolbox

**GWToolbox** is a Python-based toolbox for **multi-messenger gravitational-wave astrophysics**, supporting simulations and analyses for ground-based detectors, space-borne detectors, and pulsar timing arrays (PTAs).

## Getting Started

The quickest path to a working installation is two steps: create a virtual environment, then run `pip install -e .`. The sections below detail what that covers and what still needs to be done manually.

## 1. Create a Virtual Environment

We strongly recommend using a virtual environment. If you do not have **conda** installed, please install it first.

```bash
conda create -n gwtoolbox_env python=3.9
conda activate gwtoolbox_env
```

## 2. Install GWToolbox

From the repository root, run:

```bash
cd GWToolbox
python -m pip install -e .        # recommended: editable install
# or
python -m pip install .           # regular install
```

This single command installs GWToolbox **and** automatically pulls in all core Python dependencies (numpy, scipy, astropy, matplotlib, pandas, requests, tqdm). You do **not** need to run a separate `pip install numpy scipy ...` step.

The **editable install** (`-e`) is strongly recommended for research use: the code and all downloaded data folders (`catalogues_mHz`, `specs`, `EMRI_waveform`, ...) stay in the same directory, so every module finds its data correctly even after the data is downloaded later.

Optional feature sets can be installed at the same time:

```bash
python -m pip install -e ".[pta]"   # adds hasasia for PTA analyses
python -m pip install -e ".[ai]"    # adds gradio + openai for the AI assistant
python -m pip install -e ".[full]"  # all of the above
```

### Verify the installation

```bash
python -m pytest tests/ -v
```

The test suite covers three things:

- **Core installation** — whether all core modules import correctly and all bundled data files are locatable. These tests pass right after `pip install`.
- **Manual steps** (prefixed `test_manual_step_`) — whether each step from Section 3 has been completed. A test marked `SKIPPED` means that step is not yet done; the skip message says exactly what is missing and how to fix it.
- **Functional smoke tests** — whether the cosmology, detector noise, and antenna pattern calculations return valid results.

To see a summary of which manual steps are still pending, run:

```bash
python -m pytest tests/ -rs
```

The `S` lines in the output list each unfinished step and the command to complete it.

---

## 3. What Still Needs to Be Done Manually

The following steps are **not** handled by `pip install` and must be performed separately depending on which features you need.

### 3.1 Download Large Data Files

The detector sensitivity curves and accessory files are bundled with the package. However, the large supplementary data (source catalogues, PTA spectra, EMRI waveforms, random number tables) must be downloaded separately from Zenodo:

👉 [https://zenodo.org/records/17962656](https://zenodo.org/records/17962656)

After downloading, unzip and place the folders into the `GWToolbox` directory. Alternatively, run the included download script from inside the repository:

```bash
python download.py
```

The affected modules are `sources_mHz` (LISA galactic binaries / MBHs), `functions_pta` / `tools_pta` (PTA sensitivity), and `EM_HE` (GRB random tables). Ground-based (`sources_kHz`, `tools_earth`) and cosmology modules work without this data.

### 3.2 Space-Borne Detectors (LISA / MLDC)

The space-borne modules (`sources_mHz`, `functions_space`, `detectors_space`, `tools_space`) depend on the **Mock LISA Data Challenge (MLDC)** libraries. The required source files are already included in GWToolbox, but they must be compiled and installed manually.

```bash
cd MLDC-master/Packages
python setup_lisaxml2.py install

cd common
python setup.py install

cd ../../Waveforms/MBH_IMR/IMRPhenomD
make

cd ../../fastGB
python setup.py install
cd ../../../
```

#### EMRI Waveforms

EMRI waveform simulation requires compiling `EMRI_Kludge_Suite-master` (the `-master` suffix is from the GitHub download; it is the same as `EMRI_Kludge_Suite`):

```bash
cd EMRI_Kludge_Suite-master
make
python setup.py install
```

If you encounter any other errors during installation, please consult an AI assistant for help.

Reference: [https://github.com/alvincjk/EMRI_Kludge_Suite](https://github.com/alvincjk/EMRI_Kludge_Suite)

### 3.3 Ground-Based Detector Noise Simulation (FINESSE)

The `simulate_ligo` module uses **FINESSE** to compute custom detector noise curves. Standard analyses with the built-in sensitivity files (`aLIGO`, `ET`, `Virgo`, etc.) do not require FINESSE. Install it only if you need to simulate a custom interferometer configuration:

```bash
conda install -c conda-forge 'python=3.9' 'finesse=3.0a29'
```

FINESSE runs on IPython, which is installed automatically as a core dependency of GWToolbox. Documentation: [https://finesse.ifosim.org/docs/latest/index.html](https://finesse.ifosim.org/docs/latest/index.html)

### 3.4 Fisher Matrix Analysis (pycbc)

The `function_earth_fisher` module (parameter-estimation / Fisher matrix calculations for ground-based detectors) requires **pycbc**. Its dependency chain is heavy (lalsuite, h5py, etc.), so it is provided as an optional extra rather than a default dependency:

```bash
python -m pip install -e ".[fisher]"
```

### 3.5 Pulsar Timing Array (PTA)

Install **hasasia** to use the PTA sensitivity and SNR modules, or use the `[pta]` extra above:

```bash
pip install hasasia
```

---

## 4. AI Assistant

GWToolbox includes an **AI assistant** that can automatically generate and execute GWToolbox-based code using large language models (e.g. ChatGPT or DeepSeek).

Install the required packages with the `[ai]` extra (gradio 5.x requires Python ≥3.10; on Python 3.9 a compatible gradio 4.x is installed automatically):

```bash
python -m pip install -e ".[ai]"
```

Then launch:

```bash
cd AI_assistant/
python AI_assistant_local.py
```

Open your browser and visit [http://127.0.0.1:7860](http://127.0.0.1:7860).

> **Note**
> The AI assistant uses remote model services only. You must obtain and configure the corresponding API keys (e.g. OpenAI or DeepSeek) independently.

## 5. Online Version

If you prefer not to install GWToolbox locally, a **web-based interface** is available for common tasks:

🌐 [http://gw-universe.ihep.ac.cn/GWtoolbox.html](http://gw-universe.ihep.ac.cn/GWtoolbox.html)

## Citation

If you use **GWToolbox** in your research, please consider citing the relevant papers or acknowledging this software in your publications.
