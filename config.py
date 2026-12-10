import os

# === PATHS ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SOUNDS_DIR = os.path.join(BASE_DIR, "sounds_cut")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed_sounds")
PLOTS_DIR = os.path.join(BASE_DIR, "plotted_images")

# === AUDIO SETTINGS ===
'''
    Alternative settings to use for smaller sample size.
    SR = 16000
    WINDOW_SEC = 1.0
    OVERLAP_SEC = 0.5
    N_MELS = 128
'''
SR = 16000           # Sample rate (16kHz standard for drilling)
WINDOW_SEC = 5       # Chunk length (5 seconds)
OVERLAP_SEC = 2.5    # Overlap (2.5 seconds = 50%)
N_PEAKS = 10         # Top drilling frequencies to detect
N_MELS = 128         # Mel bins for spectrogram

# === FILE LABELS ===
def get_sound_files():
    """
    Auto-discover all .wav files in sounds_cut/ folder.
    Returns dict: {filename: label}
    Label = filename without extension (e.g., 'new_bit.wav' → 'new_bit')
    """
    if not os.path.exists(SOUNDS_DIR):
        return {}

    labels = {}
    for f in sorted(os.listdir(SOUNDS_DIR)):
        if f.endswith(".wav"):
            label = os.path.splitext(f)[0]
            labels[f] = label
    return labels
