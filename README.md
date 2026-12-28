# ALSpectra — Acoustic Feature Extraction for ALS Dysarthria

Signal-processing and acoustic feature-extraction pipeline for sustained-phonation speech recordings from the **SAND** dataset, targeting **ALSFRS-R** bulbar severity classification (classes `0–4` for ALS patients; `5` for healthy controls).

---

## Extracted Acoustic & Spectral Features (`extract_features.py`)

| Feature Family | Implementation |
| :--- | :--- |
| **Fundamental Frequency ($F_0$)** | `librosa.pyin` mean & standard deviation across `C2–C7` |
| **Energy & Amplitude** | Frame-normalised signal energy $\frac{1}{N}\sum y^2$ and mean absolute amplitude |
| **Speech / Articulation Rate** | Onset-strength envelope beat-tracking rate (events/s) |
| **Cepstral Representation** | 13 Mel-Frequency Cepstral Coefficients (MFCCs) |
| **Vocal-Tract All-Pole Model** | 12th-order Linear Predictive Coding (LPC) via pre-emphasis (`[1, -0.97]`) and custom Levinson–Durbin recursion |
| **Spectral Diagnostics** | Full FFT magnitude extraction and patient-metadata wrapper (`data_processor.py`) |

---

## Repository Structure

```text
.
├── extract_features.py   # Pitch, energy, speech rate, MFCC, and Levinson-Durbin LPC extractors
├── data_processor.py     # Patient metadata loader & FFT signal wrapper
├── sample.py             # Quick feature inspection script
└── process_1.ipynb       # Exploratory feature & spectral analysis notebook
```

## Setup

Place the SAND task dataset (`sand_task_1.xlsx` and phonation `.wav` files) under `task1/` and install dependencies (`numpy`, `pandas`, `scipy`, `librosa`, `matplotlib`, `openpyxl`).
