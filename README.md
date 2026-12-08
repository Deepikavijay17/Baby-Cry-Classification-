# Building Baby Cry Classification Using Speaker Identification

An end-to-end audio machine learning project that adapts **Speaker Identification (Speaker-ID)** acoustic feature engineering to classify infant cries into five categories: `hunger`, `pain`, `discomfort`, `tiredness`, and `belly_pain`.

## Project Structure

```text
.
├── data/
│   └── raw/
│       ├── hunger/
│       ├── pain/
│       ├── discomfort/
│       ├── tiredness/
│       └── belly_pain/
├── models/
│   ├── best_model.joblib
│   ├── scaler.joblib
│   ├── confusion_matrix.png
│   └── metrics.json
├── src/
│   ├── generate_dummy_data.py
│   ├── features.py
│   └── train.py
├── app.py
├── requirements.txt
└── README.md
```

## How Speaker-ID Features Work for Baby Cries

Speaker identification models distinguish speakers by capturing **vocal tract resonance** and **glottal/pitch dynamics** rather than spoken words. Because infant cries are non-verbal, these exact acoustic cues are ideal for separating cry types:

- **40 MFCCs + Delta & Delta-Delta MFCCs (mean & std):** Captures vocal tract spectral envelope and temporal transitions.
- **Chroma STFT:** Summarizes harmonic energy distribution across pitch classes.
- **Spectral Contrast & Spectral Centroid:** Measures spectral peaks vs. valleys (timbre/strain) and spectral brightness.
- **Zero-Crossing Rate (ZCR):** Captures breathiness and high-frequency noisiness.
- **Pitch (F0) Statistics (YIN):** Extracts fundamental frequency mean, std, min, max, and median.

## Quickstart

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate synthetic verification audio (75 `.wav` files, 15 per class):**
   ```bash
   python src/generate_dummy_data.py
   ```

3. **Train & evaluate models (SVM RBF vs. Random Forest):**
   ```bash
   python src/train.py
   ```
   This saves `models/best_model.joblib`, `models/scaler.joblib`, `models/confusion_matrix.png`, and `models/metrics.json`.

4. **Launch the Streamlit web app:**
   ```bash
   streamlit run app.py
   ```

## Using Real Datasets (Donate-a-Cry or Baby Chillanto)

To train on real infant cry recordings instead of the synthetic verification data:

1. **Download** the **Donate-a-Cry** corpus or **Baby Chillanto** dataset.
2. **Clear** the synthetic `.wav` files inside `data/raw/*/` (or replace them).
3. **Organize** your `.wav` files into the matching class subfolders under `data/raw/`:
   - `data/raw/hunger/`
   - `data/raw/pain/`
   - `data/raw/discomfort/`
   - `data/raw/tiredness/`
   - `data/raw/belly_pain/`
   *(Any additional class subfolder you add under `data/raw/` is automatically discovered by `src/train.py`.)*
4. **Re-run training:**
   ```bash
   python src/train.py
   ```
   The preprocessing pipeline in `src/features.py` automatically resamples `.wav` files to 22,050 Hz, trims leading/trailing silence, normalizes amplitude, and pads/truncates to 3 seconds before extracting features and updating `models/`.
