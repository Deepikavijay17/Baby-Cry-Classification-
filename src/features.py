"""Speaker-identification acoustic feature extraction for baby cry audio.

Provides preprocessing (resampling to 22,050 Hz, silence trimming, amplitude
normalization, and fixed 3-second padding/truncation) and extracts a 1D
feature vector capturing vocal tract and pitch characteristics:
- 40 MFCCs (mean & std)
- Delta & Delta-Delta MFCCs (mean & std)
- Chroma STFT (mean & std)
- Spectral Contrast & Spectral Centroid (mean & std)
- Zero-Crossing Rate (mean & std)
- Fundamental Frequency / Pitch F0 statistics via YIN
"""

from __future__ import annotations

import io
import os
from pathlib import Path
import tempfile
from typing import BinaryIO

os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

import librosa
import numpy as np
import soundfile as sf

SAMPLE_RATE = 22050
DURATION_SEC = 3.0
TARGET_LENGTH = int(SAMPLE_RATE * DURATION_SEC)
N_MFCC = 40


def load_and_preprocess(
    audio_source: str | Path | bytes | BinaryIO,
    sample_rate: int = SAMPLE_RATE,
    target_length: int = TARGET_LENGTH,
) -> tuple[np.ndarray, int]:
    """Load audio, resample, trim silence, normalize, and pad/truncate to 3s."""
    if isinstance(audio_source, (str, Path)):
        y, sr = librosa.load(str(audio_source), sr=sample_rate, mono=True)
    else:
        if isinstance(audio_source, bytes):
            buffer = io.BytesIO(audio_source)
        else:
            audio_source.seek(0)
            buffer = io.BytesIO(audio_source.read())
        y, sr = sf.read(buffer, dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if sr != sample_rate:
            y = librosa.resample(y, orig_sr=sr, target_sr=sample_rate)
            sr = sample_rate

    y_trimmed, _ = librosa.effects.trim(y, top_db=25)
    if len(y_trimmed) > 0:
        y = y_trimmed

    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak

    if len(y) < target_length:
        y = np.pad(y, (0, target_length - len(y)), mode="constant")
    elif len(y) > target_length:
        y = y[:target_length]

    return y.astype(np.float32), sr


def _summarize_2d(matrix: np.ndarray) -> np.ndarray:
    """Compute mean and standard deviation across time frames (axis=1)."""
    return np.concatenate([np.mean(matrix, axis=1), np.std(matrix, axis=1)])


def extract_features_from_waveform(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract a 1D speaker-ID acoustic feature vector from a preprocessed waveform."""
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    delta_mfccs = librosa.feature.delta(mfccs)
    delta2_mfccs = librosa.feature.delta(mfccs, order=2)

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y=y)

    f0 = librosa.yin(y, fmin=100.0, fmax=1000.0, sr=sr)
    voiced_f0 = f0[(~np.isnan(f0)) & (f0 >= 100.0) & (f0 <= 950.0)]
    if len(voiced_f0) > 0:
        f0_stats = np.array(
            [
                np.mean(voiced_f0),
                np.std(voiced_f0),
                np.min(voiced_f0),
                np.max(voiced_f0),
                np.median(voiced_f0),
            ],
            dtype=np.float32,
        )
    else:
        f0_stats = np.zeros(5, dtype=np.float32)

    feature_vector = np.concatenate(
        [
            _summarize_2d(mfccs),
            _summarize_2d(delta_mfccs),
            _summarize_2d(delta2_mfccs),
            _summarize_2d(chroma),
            _summarize_2d(spectral_contrast),
            _summarize_2d(spectral_centroid),
            _summarize_2d(zcr),
            f0_stats,
        ]
    )
    return np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_features(audio_source: str | Path | bytes | BinaryIO) -> np.ndarray:
    """Load, preprocess, and extract the 1D feature vector for an audio source."""
    y, sr = load_and_preprocess(audio_source)
    return extract_features_from_waveform(y, sr)
