"""Generate realistic synthetic baby cry .wav files for pipeline verification.

Creates 15 synthetic 3-second .wav files at 22,050 Hz for each of the 5 cry
classes (`hunger`, `pain`, `discomfort`, `tiredness`, `belly_pain`) inside
`data/raw/<class_name>/`.

Uses a glottal-style harmonic source shaped by vocal-tract formant resonances
and class-specific pitch (F0) contours, burst envelopes, and breathy noise so
the classifier learns genuine acoustic differences (pitch, cadence, strain,
spectral brightness, and modulation).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf

SAMPLE_RATE = 22050
DURATION_SEC = 3.0
NUM_SAMPLES_PER_CLASS = 15
CLASSES = ["hunger", "pain", "discomfort", "tiredness", "belly_pain"]


def _glottal_source(
    t: np.ndarray,
    f0_curve: np.ndarray,
    num_harmonics: int,
    rolloff: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize a rich glottal-like harmonic pulse train from an F0 curve."""
    phase = 2.0 * np.pi * np.cumsum(f0_curve) / SAMPLE_RATE
    signal = np.zeros_like(t)
    for k in range(1, num_harmonics + 1):
        weight = 1.0 / (k ** rolloff)
        phase_offset = rng.uniform(0.0, 2.0 * np.pi)
        signal += weight * np.sin(k * phase + phase_offset)
    return signal


def _apply_vocal_tract_formants(
    signal: np.ndarray,
    f1_hz: float,
    f2_hz: float,
) -> np.ndarray:
    """Shape a source signal with two vocal-tract formant resonances (F1, F2)."""
    sos1 = butter(2, [max(250.0, f1_hz * 0.72), min(9500.0, f1_hz * 1.35)], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    sos2 = butter(2, [max(800.0, f2_hz * 0.78), min(9800.0, f2_hz * 1.25)], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    formant_1 = sosfilt(sos1, signal)
    formant_2 = sosfilt(sos2, signal)
    return 0.65 * signal + 0.85 * formant_1 + 0.45 * formant_2


def _burst_envelope(
    t: np.ndarray,
    centers: list[float],
    widths: list[float],
    sharpness: float = 2.0,
) -> np.ndarray:
    """Build a smooth or sharp multi-burst amplitude envelope."""
    env = np.zeros_like(t)
    for c, w in zip(centers, widths):
        burst = np.exp(-0.5 * np.abs((t - c) / w) ** sharpness)
        env = np.maximum(env, burst)
    return env


def synthesize_cry(cry_class: str, rng: np.random.Generator) -> np.ndarray:
    """Generate a single 3-second synthetic cry waveform for `cry_class`."""
    n_samples = int(SAMPLE_RATE * DURATION_SEC)
    t = np.linspace(0.0, DURATION_SEC, n_samples, endpoint=False)

    if cry_class == "hunger":
        # Rhythmic rising-falling cries around 370-465 Hz
        base_f0 = rng.uniform(370.0, 465.0)
        mod_freq = rng.uniform(0.7, 1.15)
        f0_curve = base_f0 + rng.uniform(35.0, 65.0) * np.sin(2.0 * np.pi * mod_freq * t + rng.uniform(0, 1.0))
        env = _burst_envelope(
            t,
            centers=[0.55 + rng.uniform(-0.08, 0.08), 1.5 + rng.uniform(-0.08, 0.08), 2.45 + rng.uniform(-0.08, 0.08)],
            widths=[rng.uniform(0.24, 0.34)] * 3,
            sharpness=rng.uniform(1.8, 2.5),
        )
        source = _glottal_source(t, f0_curve, num_harmonics=8, rolloff=1.25, rng=rng)
        shaped = _apply_vocal_tract_formants(source, f1_hz=rng.uniform(950, 1250), f2_hz=rng.uniform(2200, 2700))
        noise_level = rng.uniform(0.02, 0.05)

    elif cry_class == "pain":
        # High-pitched sharp bursts around 560-720 Hz with sudden onset
        base_f0 = rng.uniform(560.0, 720.0)
        f0_curve = base_f0 + rng.uniform(30.0, 60.0) * np.exp(-3.5 * (t % 0.9)) + rng.normal(0, 7.0, size=n_samples)
        env = _burst_envelope(
            t,
            centers=[0.42 + rng.uniform(-0.06, 0.06), 1.35 + rng.uniform(-0.06, 0.06), 2.28 + rng.uniform(-0.06, 0.06)],
            widths=[rng.uniform(0.12, 0.20)] * 3,
            sharpness=rng.uniform(4.5, 7.0),
        )
        source = _glottal_source(t, f0_curve, num_harmonics=10, rolloff=0.95, rng=rng)
        shaped = _apply_vocal_tract_formants(source, f1_hz=rng.uniform(1250, 1650), f2_hz=rng.uniform(2800, 3500))
        noise_level = rng.uniform(0.04, 0.085)

    elif cry_class == "discomfort":
        # Mid-pitched intermittent whimpering with upward inflections (300-395 Hz)
        base_f0 = rng.uniform(300.0, 395.0)
        f0_curve = base_f0 + rng.uniform(25.0, 50.0) * ((t % 0.72) / 0.72)
        env = _burst_envelope(
            t,
            centers=[0.35 + rng.uniform(-0.05, 0.05), 1.05 + rng.uniform(-0.05, 0.05), 1.85 + rng.uniform(-0.05, 0.05), 2.55 + rng.uniform(-0.05, 0.05)],
            widths=[rng.uniform(0.11, 0.17)] * 4,
            sharpness=rng.uniform(2.0, 3.0),
        )
        source = _glottal_source(t, f0_curve, num_harmonics=6, rolloff=1.45, rng=rng)
        shaped = _apply_vocal_tract_formants(source, f1_hz=rng.uniform(800, 1050), f2_hz=rng.uniform(1900, 2350))
        noise_level = rng.uniform(0.025, 0.06)

    elif cry_class == "tiredness":
        # Lower-pitched, descending drawls (250-345 Hz gliding down)
        base_f0 = rng.uniform(285.0, 345.0)
        f0_curve = base_f0 - rng.uniform(45.0, 75.0) * (t / DURATION_SEC) + 12.0 * np.sin(2.0 * np.pi * 0.4 * t)
        env = _burst_envelope(
            t,
            centers=[0.88 + rng.uniform(-0.1, 0.1), 2.15 + rng.uniform(-0.1, 0.1)],
            widths=[rng.uniform(0.36, 0.50), rng.uniform(0.36, 0.48)],
            sharpness=rng.uniform(1.6, 2.3),
        )
        source = _glottal_source(t, f0_curve, num_harmonics=5, rolloff=1.7, rng=rng)
        shaped = _apply_vocal_tract_formants(source, f1_hz=rng.uniform(650, 900), f2_hz=rng.uniform(1550, 2000))
        noise_level = rng.uniform(0.015, 0.04)

    elif cry_class == "belly_pain":
        # Strained fluctuating cries with rapid tremolo/warble (465-555 Hz)
        base_f0 = rng.uniform(465.0, 555.0)
        warble_rate = rng.uniform(11.0, 16.5)
        f0_curve = base_f0 + rng.uniform(35.0, 55.0) * np.sin(2.0 * np.pi * warble_rate * t)
        tremolo = 0.65 + 0.35 * np.sin(2.0 * np.pi * warble_rate * t)
        env = _burst_envelope(
            t,
            centers=[0.7 + rng.uniform(-0.08, 0.08), 2.0 + rng.uniform(-0.08, 0.08)],
            widths=[rng.uniform(0.30, 0.42), rng.uniform(0.30, 0.42)],
            sharpness=rng.uniform(3.2, 4.8),
        ) * tremolo
        source = _glottal_source(t, f0_curve, num_harmonics=9, rolloff=1.05, rng=rng)
        shaped = _apply_vocal_tract_formants(source, f1_hz=rng.uniform(1100, 1450), f2_hz=rng.uniform(2500, 3100))
        noise_level = rng.uniform(0.035, 0.075)

    else:
        raise ValueError(f"Unknown cry class: {cry_class}")

    signal = shaped * env + rng.normal(0.0, noise_level, size=n_samples)

    max_abs = np.max(np.abs(signal))
    if max_abs > 0:
        signal = 0.85 * (signal / max_abs)
    return signal.astype(np.float32)


def generate_dataset(output_root: Path | str = "data/raw", seed: int = 42) -> int:
    """Generate synthetic .wav files for all classes and return total file count."""
    root = Path(output_root)
    rng = np.random.default_rng(seed)
    total_files = 0

    for cry_class in CLASSES:
        class_dir = root / cry_class
        class_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(1, NUM_SAMPLES_PER_CLASS + 1):
            audio = synthesize_cry(cry_class, rng)
            out_path = class_dir / f"{cry_class}_{idx:02d}.wav"
            sf.write(out_path, audio, SAMPLE_RATE, subtype="PCM_16")
            total_files += 1

    return total_files


if __name__ == "__main__":
    count = generate_dataset()
    print(f"Generated {count} synthetic .wav files across {len(CLASSES)} classes in data/raw/.")
