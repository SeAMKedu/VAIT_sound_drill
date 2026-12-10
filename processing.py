import os

import librosa
import numpy as np
from scipy.signal import find_peaks

from config import (
    N_MELS,
    N_PEAKS,
    OVERLAP_SEC,
    PROCESSED_DIR,
    SR,
    WINDOW_SEC,
    get_sound_files,
)


def load_and_align_audio(audio_path, sr=SR):
    """
    Load audio and normalize to [-1, 1].

    The audio files are already cut to start at the drilling point,
    so no additional alignment is needed.

    Returns: y_aligned, sr, start_sample=0, duration_sec
    """
    y, sr = librosa.load(audio_path, sr=sr, mono=True)
    y = y / (np.max(np.abs(y)) + 1e-9)

    return y, sr, 0, len(y) / sr


def chunk_audio(y, sr, window_sec=WINDOW_SEC, overlap_sec=OVERLAP_SEC):
    """
        Split audio into overlapping chunks.
        Short recordings are zero-padded to one full window.
    """

    if sr <= 0 or window_sec <= 0:
        raise ValueError("Invalid sample rate or window length")

    if not 0 <= overlap_sec < window_sec:
        raise ValueError("Invalid overlap")

    window_size = int(window_sec * sr)
    hop_size = int((window_sec - overlap_sec) * sr)

    if window_size < 1 or hop_size < 1:
        raise ValueError("Window or hop size is too small")

    if len(y) == 0:
        raise ValueError("Audio recording is empty")

    # Pad short recordings
    if len(y) < window_size:
        y = np.pad(
            y,
            (0, window_size - len(y)),
            mode="constant"
        )

    usable = (len(y) - window_size) // hop_size + 1

    idx = (
        np.arange(usable)[:, None] * hop_size
        + np.arange(window_size)
    )

    return y[idx]


def extract_mel_spectrogram(y, sr, n_mels=N_MELS):
    """
    Convert audio to log-mel spectrogram.
    Alternative settings:
        n_fft=512
        hop_length=128
    """
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, n_fft=2048, hop_length=512)

    return librosa.power_to_db(S, ref=1.0) # librosa.power_to_db(S, ref=1.0) tai librosa.power_to_db(S, ref=np.max)


def find_drilling_frequencies(y, sr, n_peaks=N_PEAKS):
    """Find dominant drilling frequencies from the aligned audio."""
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    avg_power = np.mean(S ** 2, axis=1)

    peaks, props = find_peaks(avg_power, prominence=0.005, distance=5, height=0.01)
    peak_powers = props['peak_heights']
    sorted_indices = np.argsort(peak_powers)[::-1]
    top_peaks = peaks[sorted_indices][:n_peaks]

    return freqs[top_peaks]


def compute_chunk_features(chunks, sr):
    """
    Compute per-chunk features: RMS, spectral centroid, spectral bandwidth.
    Returns dict with numpy arrays.
    """
    rms_list = []
    centroid_list = []
    bandwidth_list = []

    for c in chunks:
        # RMS
        rms = np.sqrt(np.mean(c ** 2))
        rms_list.append(rms)

        # Spectral features
        S = np.abs(librosa.stft(c, n_fft=2048, hop_length=512)) ** 2
        freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
        avg_power = np.mean(S, axis=1)

        # Spectral centroid
        if np.sum(avg_power) > 0:
            centroid = np.sum(freqs * avg_power) / np.sum(avg_power)
        else:
            centroid = 0
        centroid_list.append(centroid)

        # Spectral bandwidth
        if np.sum(avg_power) > 0:
            bandwidth = np.sqrt(np.sum(((freqs - centroid) ** 2) * avg_power) / np.sum(avg_power))
        else:
            bandwidth = 0
        bandwidth_list.append(bandwidth)

    return {
        "rms": np.array(rms_list),
        "centroid": np.array(centroid_list),
        "bandwidth": np.array(bandwidth_list),
    }


def compute_power_bands(chunks, sr):
    """
    Compute power in different frequency bands for each chunk.
    Returns dict with band power arrays.
    """
    bands = {
        "low": (0, 500),
        "mid": (500, 1500),
        "high": (1500, 4000),
        "ultra": (4000, 8000),
    }

    band_powers = {band: [] for band in bands}

    for c in chunks:
        S = np.abs(librosa.stft(c, n_fft=2048, hop_length=512)) ** 2
        freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
        avg_power = np.mean(S, axis=1)

        for band_name, (f_low, f_high) in bands.items():
            mask = (freqs >= f_low) & (freqs < f_high)
            band_powers[band_name].append(np.sum(avg_power[mask]))

    return {band: np.array(powers) for band, powers in band_powers.items()}


def process_all_sounds(sounds_dir):
    """Process all .wav files in sounds_dir."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    labels = get_sound_files()
    data = {}

    print("  [PROCESSING]")
    for filename, label in labels.items():
        wav_path = os.path.join(sounds_dir, filename)
        y_aligned, sr, start_sample, duration_sec = load_and_align_audio(wav_path)
        print(f"    {label}: start={start_sample/sr:.1f}s, duration={duration_sec:.1f}s")

        try:
            chunks = chunk_audio(y_aligned, sr)
        except ValueError as e:
            print(f"    [SKIP] {label}: {e}")
            continue
        print(f"    {label}: {len(chunks)} chunks")

        # Full spectrogram from the entire original signal (no chunk overlap
        # distortion, so the time axis reflects real temporal progression)
        full_spectrogram = extract_mel_spectrogram(y_aligned, sr)
        spectrograms = np.array([extract_mel_spectrogram(c, sr) for c in chunks])
        drilling_freqs = find_drilling_frequencies(y_aligned, sr)
        features = compute_chunk_features(chunks, sr)
        band_powers = compute_power_bands(chunks, sr)

        data[label] = {
            "chunks": chunks,
            "spectrograms": spectrograms,
            "full_spectrogram": full_spectrogram,
            "duration_sec": duration_sec,
            "drilling_freqs": drilling_freqs,
            "features": features,
            "band_powers": band_powers,
        }

    return data
