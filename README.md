# Evaluating Multi-Task Deep Learning for Hijaiyah Pronunciation Error Detection in Isolated Letter Recordings

Research code for detecting pronunciation errors in isolated Hijaiyah letter recordings using multi-task deep learning (CNN / CRNN).

## Repository Structure

```
.
├── src/
│   ├── common.py                  # Shared code
│   └── models.py                  # Model definitions
├── 01_preprocessing.ipynb
├── 02_audit_dedup.ipynb
├── 03_split_dataset.ipynb
├── 04_ekstraksi_fitur.ipynb
├── 05_arsitektur.ipynb
├── 06_training_multitask.ipynb
├── 07_evaluasi_baseline.ipynb
├── 08_verifikasi_training.ipynb
├── 09_verifikasi_evaluasi.ipynb
├── 10_laporan_akhir.ipynb
├── R1_revisi_reviewer.ipynb
├── R2_revisi_reviewer.ipynb
├── T1_demo_inference.ipynb
├── T2_baseline_ssl.ipynb
├── T3_audit_buta.ipynb
└── splits.csv
```

## Notebooks

Run the main notebooks in numerical order.

| Notebook | Purpose |
|---|---|
| `01_preprocessing` | Audio preprocessing |
| `02_audit_dedup` | Data audit and deduplication |
| `03_split_dataset` | Dataset splitting |
| `04_ekstraksi_fitur` | Feature extraction |
| `05_arsitektur` | Model architecture |
| `06_training_multitask` | Multi-task training |
| `07_evaluasi_baseline` | Baseline evaluation |
| `08_verifikasi_training` | Training verification |
| `09_verifikasi_evaluasi` | Evaluation verification |
| `10_laporan_akhir` | Final report |
| `R1_revisi_reviewer`, `R2_revisi_reviewer` | Additional analyses for reviewer revisions |
| `T1_demo_inference` | Inference demo |
| `T2_baseline_ssl` | Self-supervised learning (SSL) baseline |
| `T3_audit_buta` | Blind audit |

Notebook outputs have been cleared.

## Data Split

`splits.csv` assigns each recording to a data split.

| Column | Description |
|---|---|
| `audio_id` | Recording identifier |
| `speaker_id` | Anonymized speaker code (e.g., `SPK001`) |
| `split` | Split assignment (e.g., `train`) |

## Requirements

- Python 3
- Jupyter Notebook, JupyterLab, or Google Colab
- Third-party libraries imported by the code:

| Category | Packages |
|---|---|
| Deep learning | `torch`, `transformers` |
| Audio processing | `librosa`, `soundfile` |
| Scientific computing | `numpy`, `pandas`, `scipy`, `scikit-learn` |
| Visualization and utilities | `matplotlib`, `tqdm`, `ipython` |
| Interactive interface | `gradio` |

Install them with:

```bash
pip install torch transformers librosa soundfile numpy pandas scipy scikit-learn matplotlib tqdm ipython gradio jupyterlab
```

Some notebooks import modules from the `google` namespace (e.g., Google Colab utilities), which are preinstalled in Colab and may need adjustment when running locally.

## Usage

```bash
git clone https://github.com/suhardinahruddin/hijaiyah-mispronunciation-detection.git
cd hijaiyah-mispronunciation-detection
jupyter lab
```

Adjust the data paths in the notebooks to match your local setup. Running the full pipeline requires the audio data and related files that are not part of this repository.

## Data Availability

Audio recordings and speaker identity data are **not included** in this repository to protect participant privacy. Model checkpoints are not included either.

## Authors

- Suhardi Nahruddin, Universitas Dipa Makassar
- Rismayani, Universitas Dipa Makassar
- Husain T, Universitas Dipa Makassar
