import os

from config import PLOTS_DIR, SOUNDS_DIR, get_sound_files
from plotting import generate_all_plots
from processing import process_all_sounds


def main():
    print(f"""
╔══════════════════════════════════════════════════╗
║   DRILL BIT SOUND ANALYSIS                       ║
║   Sounds:    {SOUNDS_DIR}
╚══════════════════════════════════════════════════╝
    """)

    # Step 1: Discover files
    print("\n[1/3] Scanning sounds_cut/ folder...")
    labels = get_sound_files()

    if not labels:
        print(f"  ✗ No .wav files found in {SOUNDS_DIR}/")
        print("    Place your .wav files there and run again.")
        return

    for filename, label in labels.items():
        path = os.path.join(SOUNDS_DIR, filename)
        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"  ✓ {filename} → label: {label} ({size_mb:.1f} MB)")

    # Step 2: Process (or load from cache)
    print("\n[2/3] Processing audio...")
    data = process_all_sounds(SOUNDS_DIR)

    if not data:
        print("  ✗ No data processed")
        return

    # Step 3: Plot
    print("\n[3/3] Generating visualizations...")
    generate_all_plots(data)

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    ref_chunks = None
    for label, d in data.items():
        freqs_str = ", ".join([f"{f:.0f}Hz" for f in d['drilling_freqs'][:3]])
        print(f"  {label:34s}: {len(d['chunks'])} chunks | freqs: {freqs_str}")
        if ref_chunks is None:
            ref_chunks = len(d['chunks'])
        elif abs(len(d['chunks']) - ref_chunks) > max(2, 0.05 * ref_chunks):
            print(f"  WARNING: {label} has different chunk count!")
    print(f"{'='*60}")
    print(f"\nDone! Check plots in: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
