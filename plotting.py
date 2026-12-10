"""
Plotting module for drill bit sound analysis.

All plots use the FULL audio data (all chunks) for meaningful ML analysis.
The data is aligned so all files start at the same point (first sound after silence).
"""
import os
from itertools import combinations

import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from config import OVERLAP_SEC, PLOTS_DIR, PROCESSED_DIR, SR, WINDOW_SEC


def plot_waveforms(data, output_dir=PLOTS_DIR):
    """
    Time-domain waveforms for first 5 seconds of each file.

    Purpose: Shows the raw audio signal shape and amplitude.
    Use: Quick visual check that alignment worked correctly.
    """
    os.makedirs(output_dir, exist_ok=True)
    labels = list(data.keys())
    if not labels:
        print("  [SKIP] plot_waveforms: no data")
        return
    fig, axes = plt.subplots(len(labels), 1, figsize=(14, 3 * len(labels)), squeeze=False)
    for i, label in enumerate(labels):
        chunks = data[label]["chunks"]
        # Get first chunk's waveform
        y = chunks[0]
        t = np.arange(len(y)) / SR
        ax = axes[i][0]
        ax.plot(t, y, '#1f77b4', alpha=0.7, linewidth=0.5)
        ax.set_title(f"{label} — Time domain (first chunk)", fontsize=12)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.set_xlim(0, min(5, len(y)/SR))
        ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "waveforms.png"), dpi=150)
    plt.close(fig)


def plot_spectra(data, output_dir=PLOTS_DIR):
    """
    Average power spectral density for each file.

    Purpose: Shows which frequencies dominate in each drill bit.
    Use: Compare frequency signatures between drill bits.
    """
    os.makedirs(output_dir, exist_ok=True)
    labels = list(data.keys())
    if not labels:
        print("  [SKIP] plot_spectra: no data")
        return
    fig, axes = plt.subplots(1, len(labels), figsize=(6 * len(labels), 4), squeeze=False)
    for i, label in enumerate(labels):
        chunks = data[label]["chunks"]
        # Average PSD over first 10 chunks
        psds = []
        for c in chunks[:10]:
            S = np.abs(librosa.stft(c, n_fft=2048, hop_length=512)) ** 2
            psds.append(np.mean(S, axis=1))
        avg_psd = np.mean(psds, axis=0)
        freqs = librosa.fft_frequencies(sr=SR, n_fft=2048)

        ax = axes[0][i]
        ax.semilogy(freqs, avg_psd, '#1f77b4', linewidth=1.5)
        ax.set_title(f"{label}\nAverage PSD", fontsize=12)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Power")
        ax.set_xlim(0, 8000)
        ax.grid(alpha=0.2, which='both')
    plt.suptitle("Power Spectral Density (First 10 Chunks Average)", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "spectra.png"), dpi=150)
    plt.close(fig)


def plot_feature_trends(data, output_dir=PLOTS_DIR):
    """
    Time series of extracted features for ALL chunks.

    Purpose: Shows how energy, spectral centroid, and bandwidth change over time.
    Use: Detect patterns, anomalies, or drill bit wear over the drilling process.
    """
    os.makedirs(output_dir, exist_ok=True)
    labels = list(data.keys())
    if not labels:
        print("  [SKIP] plot_feature_trends: no data")
        return

    n_files = len(labels)
    fig, axes = plt.subplots(3, n_files, figsize=(4 * n_files, 10), squeeze=False)
    features = ["rms", "centroid", "bandwidth"]
    feature_names = ["RMS (Energy)", "Spectral Centroid", "Spectral Bandwidth"]

    for row, (feat, fname) in enumerate(zip(features, feature_names)):
        for i, label in enumerate(labels):
            fdata = data[label]["features"][feat]
            t = np.arange(len(fdata)) * (WINDOW_SEC - OVERLAP_SEC)  # 5s per chunk
            axes[row][i].plot(t, fdata, linewidth=1, alpha=0.8)
            if row == 0:
                axes[row][i].set_title(f"{label}", fontsize=10)
            axes[row][i].set_ylabel(fname)
            axes[row][i].grid(alpha=0.2)

        axes[row][0].set_ylabel(fname)

    for ax in axes.flatten():
        ax.set_xlabel("Time (s)")

    plt.suptitle("Feature Trends Over Time (ALL chunks)", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "feature_trends.png"), dpi=150)
    plt.close(fig)


def plot_band_power(data, output_dir=PLOTS_DIR):
    """
    Band power comparison across files.

    Purpose: Shows energy distribution across frequency bands (low/mid/high/ultra).
    Use: Identify which frequency bands differ between drill bits.
    """
    os.makedirs(output_dir, exist_ok=True)
    labels = list(data.keys())
    if not labels:
        print("  [SKIP] plot_band_power: no data")
        return

    bands = ["low", "mid", "high", "ultra"]
    band_labels = ["0-500 Hz", "500-1500 Hz", "1500-4000 Hz", "4000-8000 Hz"]

    fig, axes = plt.subplots(1, len(labels), figsize=(6 * len(labels), 5), squeeze=False)

    for i, label in enumerate(labels):
        bp = data[label]["band_powers"]
        # Average power in each band
        band_averages = [np.mean(bp[b]) for b in bands]

        x = np.arange(len(bands))
        axes[0][i].bar(x, band_averages, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
        axes[0][i].set_title(f"{label}", fontsize=12)
        axes[0][i].set_xticks(x)
        axes[0][i].set_xticklabels(band_labels, rotation=45, ha='right')
        axes[0][i].set_ylabel("Avg Power")
        axes[0][i].grid(alpha=0.2, axis='y')

    plt.suptitle("Average Band Power Distribution", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "band_power.png"), dpi=150)
    plt.close(fig)


def plot_comparison_radar(data, output_dir=PLOTS_DIR):
    """
    Radar chart comparing key metrics across files.

    Purpose: Visual comparison of normalized features.
    Use: Quick overview of how drill bits differ in overall characteristics.
    """
    os.makedirs(output_dir, exist_ok=True)
    labels = list(data.keys())
    if len(labels) < 2:
        print("  [SKIP] plot_comparison_radar: need at least 2 files")
        return

    fig, axes = plt.subplots(1, len(labels), figsize=(6 * len(labels), 5), squeeze=False)

    # Compute summary metrics for each file
    metrics = ["rms_mean", "rms_std", "centroid_mean", "bandwidth_mean"]
    metric_labels = ["RMS Mean", "RMS Std", "Centroid Mean", "Bandwidth Mean"]

    file_stats = {}
    for label in labels:
        fdata = data[label]["features"]
        file_stats[label] = {
            "rms_mean": np.mean(fdata["rms"]),
            "rms_std": np.std(fdata["rms"]),
            "centroid_mean": np.mean(fdata["centroid"]),
            "bandwidth_mean": np.mean(fdata["bandwidth"]),
        }

    # Normalize each metric across files
    norm_metrics = {}
    for m in metrics:
        values = [file_stats[l][m] for l in labels]
        max_val = max(values) if max(values) > 0 else 1
        norm_metrics[m] = {l: file_stats[l][m] / max_val for l in labels}

    # Plot radar for each file
    for i, label in enumerate(labels):
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        values = [norm_metrics[m][label] for m in metrics]
        values += values[:1]  # Close the loop
        angles += angles[:1]

        ax = axes[0][i]
        ax.plot(angles, values, 'o-', linewidth=2, label=label)
        ax.fill(angles, values, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_labels, fontsize=9)
        ax.set_ylim(0, 1.2)
        ax.set_title(f"{label}", fontsize=12)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)

    plt.suptitle("Feature Comparison Radar (Normalized)", fontsize=14, y=1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "comparison_radar.png"), dpi=150)
    plt.close(fig)


def plot_mel_comparison(data, output_dir=PLOTS_DIR):
    """
    Mel-spectrograms of first chunk, aligned across files.

    Purpose: Visual comparison of frequency content over time.
    Use: See how drill bits sound different at the same point in time.
    """
    os.makedirs(output_dir, exist_ok=True)
    n = len(data)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), squeeze=False)
    for i, (label, d) in enumerate(data.items()):
        spec = d["spectrograms"][0]
        axes[0][i].imshow(spec, aspect="auto", cmap="magma",
                          interpolation="bilinear", origin="lower")
        axes[0][i].set_title(f"{label}\nMel-Spectrogram (first chunk)", fontsize=12)
        axes[0][i].set_xlabel("Time (frames)")
        axes[0][i].set_ylabel("Mel bin")
    plt.suptitle("Mel-Spectrograms Aligned Across Files", fontsize=15, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "mel_comparison.png"), dpi=150)
    plt.close(fig)


def plot_drilling_segmentation(data, output_dir=PLOTS_DIR):
    """
    Drilling band power per chunk across ALL time.

    Purpose: Shows energy pattern over the entire drilling process.
    Use: Detect when drilling is active, identify patterns or anomalies.
    """
    os.makedirs(output_dir, exist_ok=True)
    n = len(data)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 1, figsize=(14, 3 * n), squeeze=False)
    for i, (label, d) in enumerate(data.items()):
        powers = np.array([np.mean(np.abs(librosa.stft(
            c, n_fft=2048, hop_length=512)) ** 2) for c in d["chunks"]])
        t = np.arange(len(powers)) * (WINDOW_SEC - OVERLAP_SEC) # hop_sec = 5s
        ax = axes[i][0]
        ax.plot(t, powers, 'g-', linewidth=1.5, label='Drilling Band Power')
        threshold = np.mean(powers) + 0.5 * np.std(powers)
        ax.axhline(y=threshold, color='red', linestyle='--', linewidth=1.5,
                   label='Threshold')
        ax.fill_between(t, powers, powers > threshold, alpha=0.3, color='green')
        ax.set_title(f"{label} — Drilling Power over FULL Duration")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Spectral Power")
        ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "drilling_segmentation.png"), dpi=150)
    plt.close(fig)


def plot_feature_heatmap(data, output_dir=PLOTS_DIR):
    """
    Stack per-chunk mel-spectrograms and save as ML features.

    Purpose: Creates feature matrices for machine learning.
    Use: Direct input to neural networks or other ML models.
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    for label, d in data.items():
        stack = np.array(d["spectrograms"], dtype=np.float32)
        np.save(os.path.join(PROCESSED_DIR, f"{label}_features.npy"), stack)

    fig, axes = plt.subplots(1, len(data), figsize=(4 * len(data), 3), squeeze=False)
    for i, (label, d) in enumerate(data.items()):
        spec = d["spectrograms"][0]
        axes[0][i].imshow(spec, aspect="auto", cmap="inferno",
                          interpolation="nearest", origin="lower")
        axes[0][i].set_title(label)
        axes[0][i].set_xlabel("Mel bin")
        axes[0][i].set_ylabel("Frames")
    plt.suptitle("ML Feature Stacks", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "feature_map.png"), dpi=150)
    plt.close(fig)


def plot_segmentation_check(data, output_dir=PLOTS_DIR):
    """
    RMS trace for each file to verify alignment.

    Purpose: Shows the signal structure and confirms proper silence trimming.
    Use: Debug alignment issues.
    """
    os.makedirs(output_dir, exist_ok=True)
    labels = list(data.keys())
    if not labels:
        print("  [SKIP] plot_segmentation_check: no data")
        return
    fig, axes = plt.subplots(len(labels), 1, figsize=(14, 3 * len(labels)), squeeze=False)
    for i, label in enumerate(labels):
        chunks = data[label]["chunks"]
        # Compute RMS for visualization
        y_sample = chunks[0]
        step = int(0.1 * SR)  # 0.1s frames
        n = len(y_sample) // step
        frames = y_sample[: n * step].reshape(n, step)
        rms = np.sqrt(np.mean(frames ** 2, axis=1))
        t = np.arange(len(rms)) * 0.1
        ax = axes[i][0]
        ax.plot(t, rms, lw=0.8)
        ax.set_title(f"{label} — RMS after alignment (first chunk)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("RMS")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "segmentation_check.png"), dpi=150)
    plt.close(fig)


def plot_full_spectrogram(data, output_dir=PLOTS_DIR):
    """
    Full mel-spectrogram computed from the entire original audio signal.

    Purpose: Complete time-frequency view of the entire drilling process.
    Use: See patterns, anomalies, and how sound evolves over time.
    """
    os.makedirs(output_dir, exist_ok=True)
    labels = list(data.keys())
    if not labels:
        print("  [SKIP] plot_full_spectrogram: no data")
        return

    fig, axes = plt.subplots(len(labels), 1, figsize=(14, 4 * len(labels)), squeeze=False)
    for i, label in enumerate(labels):
        d = data[label]
        if "full_spectrogram" not in d:
            print(f"  [SKIP] plot_full_spectrogram: no full spectrogram for '{label}'")
            continue

        full_spec = d["full_spectrogram"]
        duration = d.get("duration_sec", full_spec.shape[1] * 512 / SR)

        ax = axes[i][0]
        im = ax.imshow(full_spec, aspect="auto", cmap="magma",
                      interpolation="bilinear", origin="lower",
                      extent=[0, duration, 0, full_spec.shape[0]])
        ax.set_title(f"{label}\nFull Mel-Spectrogram ({duration:.1f} s)", fontsize=12)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Mel bin")
        plt.colorbar(im, ax=ax, label="Power (dB)")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "full_spectrogram.png"), dpi=150)
    plt.close(fig)


def plot_mfcc(data, output_dir=PLOTS_DIR):
    """
    MFCC (Mel-Frequency Cepstral Coefficients) for each file.

    Purpose: Standard audio features used in ML for sound classification.
    Use: Compare the "texture" of drill sounds - what makes them different.
    """
    os.makedirs(output_dir, exist_ok=True)
    labels = list(data.keys())
    if not labels:
        print("  [SKIP] plot_mfcc: no data")
        return

    n_mfcc = 13  # Standard number of MFCC coefficients

    # Compute all MFCC stacks first so a shared color scale can be used:
    # the same color then means the same MFCC value in every subplot.
    mfcc_stacks = {}
    for label in labels:
        chunks = data[label]["chunks"]
        # Compute MFCCs for first 20 chunks (enough to see pattern)
        mfccs_list = [librosa.feature.mfcc(y=c, sr=SR, n_mfcc=n_mfcc)
                      for c in chunks[:20]]
        mfcc_stacks[label] = np.concatenate(mfccs_list, axis=1)

    all_values = np.concatenate([s.ravel() for s in mfcc_stacks.values()])
    vmin, vmax = float(all_values.min()), float(all_values.max())

    fig, axes = plt.subplots(len(labels), 1, figsize=(14, 4 * len(labels)), squeeze=False)

    for i, label in enumerate(labels):
        mfcc_stack = mfcc_stacks[label]

        ax = axes[i][0]
        im = ax.imshow(mfcc_stack, aspect="auto", cmap="viridis",
                      interpolation="nearest", origin="lower",
                      vmin=vmin, vmax=vmax)
        ax.set_title(f"{label}\nMFCCs (first 20 chunks)", fontsize=12)
        ax.set_xlabel("Time (chunks)")
        ax.set_ylabel(f"MFCC coefficient ({n_mfcc} total)")
        plt.colorbar(im, ax=ax, label="Value")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "mfcc.png"), dpi=150)
    plt.close(fig)


def plot_difference_spectrogram(data, output_dir=PLOTS_DIR):
    """
    Compare average Mel-spectrograms between all recordings.

    Generates pairwise comparisons automatically without
    predefined filenames or recording labels.

    Each comparison includes:
    - Average spectrogram of recording A
    - Average spectrogram of recording B
    - Absolute difference between spectrograms

    Uses shared color scales and time axes in seconds.
    """

    os.makedirs(output_dir, exist_ok=True)

    labels = list(data.keys())

    if len(labels) < 2:
        print(
            "  [SKIP] plot_difference_spectrogram: "
            "need at least 2 recordings"
        )
        return

    # Calculate average Mel-spectrogram for each recording
    averages = {}

    for label in labels:
        specs = data[label]["spectrograms"]
        averages[label] = np.mean(specs, axis=0)

    # Generate all unique recording pairs
    pairs = list(combinations(labels, 2))
    # Calculate global maximum difference
    #
    max_diff = max(
        np.max(np.abs(averages[a] - averages[b]))
        for a, b in pairs
    )

    n_pairs = len(pairs)

    fig, axes = plt.subplots(
        n_pairs,
        3,
        figsize=(18, 5 * n_pairs),
        squeeze=False
    )

    for row, (label_a, label_b) in enumerate(pairs):

        avg_a = averages[label_a]
        avg_b = averages[label_b]

        # Calculate absolute difference
        diff = np.abs(avg_a - avg_b)

        # Shared color scale for the two spectrograms
        vmin = min(
            np.min(avg_a),
            np.min(avg_b)
        )

        vmax = max(
            np.max(avg_a),
            np.max(avg_b)
        )

        # Time axis for one analysis chunk
        extent = [
            0,
            WINDOW_SEC,
            0,
            avg_a.shape[0]
        ]

        # === Recording A ===

        ax1 = axes[row][0]

        im1 = ax1.imshow(
            avg_a,
            aspect="auto",
            cmap="magma",
            origin="lower",
            interpolation="nearest",
            extent=extent,
            vmin=vmin,
            vmax=vmax
        )

        ax1.set_title(
            f"{label_a}\nAverage Mel-Spectrogram",
            fontsize=11
        )

        ax1.set_xlabel("Time within chunk (s)")
        ax1.set_ylabel("Mel bin")

        fig.colorbar(
            im1,
            ax=ax1,
            label="Relative Power (dB)"
        )

        # === Recording B ===

        ax2 = axes[row][1]

        im2 = ax2.imshow(
            avg_b,
            aspect="auto",
            cmap="magma",
            origin="lower",
            interpolation="nearest",
            extent=extent,
            vmin=vmin,
            vmax=vmax
        )

        ax2.set_title(
            f"{label_b}\nAverage Mel-Spectrogram",
            fontsize=11
        )

        ax2.set_xlabel("Time within chunk (s)")
        ax2.set_ylabel("Mel bin")

        fig.colorbar(
            im2,
            ax=ax2,
            label="Relative Power (dB)"
        )

        # === Difference ===

        ax3 = axes[row][2]

        im3 = ax3.imshow(
        diff,
            aspect="auto",
            cmap="viridis",
            origin="lower",
            interpolation="nearest",
            extent=extent,
            vmin=0,
            vmax=max_diff
        )

        ax3.set_title(
            f"Difference\n{label_a} vs {label_b}",
            fontsize=10
        )

        ax3.set_xlabel("Time within chunk (s)")
        ax3.set_ylabel("Mel bin")

        fig.colorbar(
            im3,
            ax=ax3,
            label="Absolute Difference (dB)"
        )

    fig.suptitle(
        "Pairwise Mel-Spectrogram Comparisons",
        fontsize=14,
        y=1.01
    )

    fig.tight_layout()

    fig.savefig(
        os.path.join(
            output_dir,
            "difference_spectrogram.png"
        ),
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_feature_histograms(data, output_dir=PLOTS_DIR):
    """
    Histograms of key features for each drill bit.

    Purpose: Show distribution of feature values - are they similar or different?
    Use: Understand if differences are consistent or variable.
    """
    os.makedirs(output_dir, exist_ok=True)
    labels = list(data.keys())
    if not labels:
        print("  [SKIP] plot_feature_histograms: no data")
        return

    features = ["rms", "centroid", "bandwidth"]
    feature_names = ["RMS (Energy)", "Spectral Centroid", "Spectral Bandwidth"]

    fig, axes = plt.subplots(3, len(labels), figsize=(5 * len(labels), 10), squeeze=False)

    for row, (feat, fname) in enumerate(zip(features, feature_names)):
        for i, label in enumerate(labels):
            fdata = data[label]["features"][feat]
            axes[row][i].hist(fdata, bins=30, alpha=0.7, color=f'C{i}')
            axes[row][i].set_title(f"{label}\nμ={np.mean(fdata):.3f}", fontsize=10)
            axes[row][i].set_xlabel(fname)
            axes[row][i].set_ylabel("Count")
            if row == 0:
                axes[row][i].set_ylabel("Count")

    for ax in axes.flatten():
        ax.grid(alpha=0.3)

    plt.suptitle("Feature Distributions (Histograms)", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "feature_histograms.png"), dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(data, output_dir=PLOTS_DIR):
    """
    Correlation heatmap of features across all files.

    Purpose: Show how features relate to each other.
    Use: Identify redundant features or complementary ones for ML.
    """
    os.makedirs(output_dir, exist_ok=True)
    labels = list(data.keys())
    if not labels:
        print("  [SKIP] plot_correlation_heatmap: no data")
        return

    # Compute correlation for each file
    fig, axes = plt.subplots(1, len(labels), figsize=(6 * len(labels), 4), squeeze=False)

    feature_keys = ["rms", "centroid", "bandwidth"]

    for i, label in enumerate(labels):
        features = data[label]["features"]
        # Stack features
        feature_matrix = np.vstack([features[k] for k in feature_keys]).T

        # Compute correlation matrix
        corr_matrix = np.corrcoef(feature_matrix.T)

        im = axes[0][i].imshow(corr_matrix, cmap="RdBu_r", vmin=-1, vmax=1)
        axes[0][i].set_title(f"{label}\nFeature Correlation", fontsize=12)
        axes[0][i].set_xticks(range(len(feature_keys)))
        axes[0][i].set_yticks(range(len(feature_keys)))
        axes[0][i].set_xticklabels(["RMS", "Centroid", "Bandwidth"], rotation=45, ha="right")
        axes[0][i].set_yticklabels(["RMS", "Centroid", "Bandwidth"])

        # Add text annotations
        for j in range(len(feature_keys)):
            for k in range(len(feature_keys)):
                axes[0][i].text(k, j, f"{corr_matrix[j, k]:.2f}",
                              ha="center", va="center", color="white" if abs(corr_matrix[j, k]) > 0.5 else "black")

        plt.colorbar(im, ax=axes[0][i])

    plt.suptitle("Feature Correlation Matrices", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "correlation_heatmap.png"), dpi=150)
    plt.close(fig)


def generate_all_plots(data):
    """Run all plots and save to output directory."""
    print(f"\n{'='*50}")
    print("Generating plots...")
    print(f"{'='*50}")

    plot_waveforms(data)                # 1. Time domain waveforms
    plot_spectra(data)                  # 2. Power spectral density
    plot_full_spectrogram(data)         # 3. Full spectrogram
    plot_mfcc(data)                     # 4. MFCCs (ML standard features)
    plot_mel_comparison(data)           # 5. Mel spectrograms
    plot_difference_spectrogram(data)   # 6. Difference visualization
    plot_drilling_segmentation(data)    # 7. Power over full time
    plot_feature_trends(data)           # 8. Feature trends (ALL chunks)
    plot_band_power(data)               # 9. Band power comparison
    plot_comparison_radar(data)         # 10. Radar comparison
    plot_feature_histograms(data)       # 11. Feature distributions
    plot_correlation_heatmap(data)      # 12. Feature correlations
    plot_feature_heatmap(data)          # 13. ML features + export
    plot_segmentation_check(data)       # 14. Verification plot

    print(f"\nAll plots saved to: {PLOTS_DIR}/")
    for f in sorted(os.listdir(PLOTS_DIR)):
        print(f"  - {f}")
