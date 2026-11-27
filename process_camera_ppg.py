import pandas as pd
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

print("=" * 45)
print("IMPROVED CAMERA PPG PROCESSING")
print("=" * 45)

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv("data/camera_ppg_raw.csv")

time = df["timestamp"].values
raw_ppg = df["red_intensity"].values

duration = time[-1] - time[0]
fs = (len(raw_ppg) - 1) / duration

print(f"\nSamples: {len(raw_ppg)}")
print(f"Recording duration: {duration:.2f} seconds")
print(f"Sampling rate: {fs:.2f} Hz")

# =========================================================
# BASIC SIGNAL INFORMATION
# =========================================================

raw_mean = np.mean(raw_ppg)
raw_std = np.std(raw_ppg)
raw_min = np.min(raw_ppg)
raw_max = np.max(raw_ppg)
raw_range = raw_max - raw_min

# Remove DC component
ppg = raw_ppg - raw_mean

# =========================================================
# BANDPASS FILTER
# =========================================================

low = 0.7
high = 3.0

nyquist = fs / 2

b, a = butter(
    3,
    [low / nyquist, high / nyquist],
    btype="band"
)

filtered_ppg = filtfilt(
    b,
    a,
    ppg
)

print("\nPPG filtering completed.")

# =========================================================
# IGNORE FIRST 5 SECONDS
# =========================================================

start_time = 5.0
start_index = int(start_time * fs)

clean_time = time[start_index:]
clean_ppg = filtered_ppg[start_index:]

print(f"Ignoring first {start_time} seconds")

# =========================================================
# SIGNAL STRENGTH BY WINDOW
# =========================================================

window_size = 5.0

print("\n========================================")
print("SIGNAL STRENGTH BY WINDOW")
print("========================================")

windows = []

current_start = start_time

while current_start < duration:

    current_end = min(
        current_start + window_size,
        duration
    )

    i1 = int(current_start * fs)
    i2 = int(current_end * fs)

    segment = filtered_ppg[i1:i2]

    if len(segment) > 10:

        segment_std = np.std(segment)

        windows.append({
            "start": current_start,
            "end": current_end,
            "std": segment_std
        })

        print(
            f"{current_start:4.1f} - "
            f"{current_end:4.1f} sec   "
            f"filtered STD = {segment_std:.4f}"
        )

    current_start += window_size

# =========================================================
# CHECK WINDOWS
# =========================================================

if len(windows) == 0:

    print("\nERROR: No usable signal windows.")
    exit(1)

# =========================================================
# SELECT USABLE WINDOWS
# =========================================================

max_std = max(
    window["std"]
    for window in windows
)

# Accept windows having at least 40%
# of the strongest window's signal strength.
strength_threshold = max_std * 0.40

usable_windows = [
    window
    for window in windows
    if window["std"] >= strength_threshold
]

print("\n========================================")
print("USABLE SIGNAL WINDOWS")
print("========================================")

print(
    f"Strongest window STD : {max_std:.4f}"
)

print(
    f"Minimum accepted STD : {strength_threshold:.4f}"
)

for window in usable_windows:

    print(
        f"{window['start']:4.1f} - "
        f"{window['end']:4.1f} sec   "
        f"STD = {window['std']:.4f}"
    )

# =========================================================
# BUILD ANALYSIS SIGNAL
# =========================================================

usable_segments = []

for window in usable_windows:

    i1 = int(window["start"] * fs)
    i2 = int(window["end"] * fs)

    usable_segments.append(
        filtered_ppg[i1:i2]
    )

analysis_signal = np.concatenate(
    usable_segments
)

# =========================================================
# PULSE DETECTION
# =========================================================

print("\n========================================")
print("PULSE DETECTION")
print("========================================")

analysis_std = np.std(
    analysis_signal
)

min_distance = int(
    fs * 0.45
)

prominence = max(
    analysis_std * 0.25,
    0.01
)

peaks, properties = find_peaks(
    analysis_signal,
    distance=min_distance,
    prominence=prominence
)

print(
    f"Detected pulse peaks: {len(peaks)}"
)

# =========================================================
# CREATE CORRESPONDING TIME ARRAY
# =========================================================

analysis_times = []

for window in usable_windows:

    window_times = time[
        int(window["start"] * fs):
        int(window["end"] * fs)
    ]

    analysis_times.extend(
        window_times
    )

analysis_times = np.array(
    analysis_times
)

# =========================================================
# PEAK TIMES
# =========================================================

if len(peaks) > 0:

    peak_times = analysis_times[peaks]

else:

    peak_times = np.array([])

# =========================================================
# PULSE INTERVALS
# =========================================================

intervals = np.diff(
    peak_times
)

# Accept pulse intervals from
# 0.40 sec to 1.43 sec.
valid_intervals = intervals[
    (intervals >= 0.40) &
    (intervals <= 1.43)
]

if len(intervals) > 0:

    valid_ratio = (
        len(valid_intervals)
        /
        len(intervals)
    )

else:

    valid_ratio = 0

print("\nPulse interval check:")

if len(intervals) > 0:

    print(
        f"Minimum interval: "
        f"{intervals.min():.3f} sec"
    )

    print(
        f"Maximum interval: "
        f"{intervals.max():.3f} sec"
    )

else:

    print(
        "No pulse intervals detected."
    )

print(
    f"Valid intervals: "
    f"{len(valid_intervals)} / "
    f"{len(intervals)}"
)

print(
    f"Valid interval ratio: "
    f"{valid_ratio * 100:.1f}%"
)

# =========================================================
# HEART RATE
# =========================================================

if len(valid_intervals) > 0:

    mean_interval = np.mean(
        valid_intervals
    )

    heart_rate = (
        60.0 /
        mean_interval
    )

else:

    mean_interval = 0
    heart_rate = 0

# =========================================================
# HRV
# =========================================================

if len(valid_intervals) >= 2:

    sdnn = np.std(
        valid_intervals,
        ddof=1
    )

    diff_intervals = np.diff(
        valid_intervals
    )

    if len(diff_intervals) > 0:

        rmssd = np.sqrt(
            np.mean(
                diff_intervals ** 2
            )
        )

    else:

        rmssd = 0

else:

    sdnn = 0
    rmssd = 0

# =========================================================
# PULSE AMPLITUDE
# =========================================================

if len(peaks) > 0:

    peak_values = (
        analysis_signal[peaks]
    )

    pulse_amplitude = np.mean(
        np.abs(peak_values)
    )

else:

    pulse_amplitude = 0

# =========================================================
# FILTERED SIGNAL STATISTICS
# =========================================================

filtered_min = np.min(
    analysis_signal
)

filtered_max = np.max(
    analysis_signal
)

filtered_range = (
    filtered_max -
    filtered_min
)

# =========================================================
# RESULTS
# =========================================================

print("\n========================================")
print("CAMERA PPG RESULTS")
print("========================================")

if len(analysis_times) > 0:

    analysis_duration = (
        analysis_times[-1]
        -
        analysis_times[0]
    )

else:

    analysis_duration = 0

print(
    f"Analysis duration    : "
    f"{analysis_duration:.2f} seconds"
)

print(
    f"Heart Rate           : "
    f"{heart_rate:.2f} BPM"
)

print(
    f"Mean pulse interval  : "
    f"{mean_interval:.4f} seconds"
)

print(
    f"SDNN                 : "
    f"{sdnn:.4f} seconds"
)

print(
    f"RMSSD                : "
    f"{rmssd:.4f} seconds"
)

print(
    f"\nRaw PPG mean         : "
    f"{raw_mean:.4f}"
)

print(
    f"Raw PPG std          : "
    f"{raw_std:.4f}"
)

print(
    f"Raw PPG range        : "
    f"{raw_range:.4f}"
)

print(
    f"\nFiltered PPG std     : "
    f"{analysis_std:.4f}"
)

print(
    f"Filtered PPG range   : "
    f"{filtered_range:.4f}"
)

print(
    f"Pulse amplitude      : "
    f"{pulse_amplitude:.4f}"
)

print(
    f"Pulse peaks          : "
    f"{len(peaks)}"
)

# =========================================================
# SIGNAL QUALITY
# =========================================================

if (
    len(peaks) >= 15
    and valid_ratio >= 0.75
    and analysis_std >= 0.05
):

    quality = "GOOD"

else:

    quality = "POOR"

print("\n========================================")
print("SIGNAL QUALITY")
print("========================================")

print(
    f"Quality: {quality}"
)

# =========================================================
# SAVE FEATURES
# =========================================================
#
# IMPORTANT:
# The first 7 columns below are the exact feature
# names used by the existing fingertip detector model.
#
# Additional features are also saved for the rest
# of the PPG pipeline.
# =========================================================

features = pd.DataFrame([{

    # -----------------------------------------------------
    # FEATURES USED BY EXISTING FINGERTIP MODEL
    # -----------------------------------------------------

    "heart_rate":
        heart_rate,

    "sdnn":
        sdnn,

    "rmssd":
        rmssd,

    "std_ppg":
        analysis_std,

    "min_ppg":
        filtered_min,

    "max_ppg":
        filtered_max,

    "num_peaks":
        len(peaks),

    # -----------------------------------------------------
    # ADDITIONAL PPG FEATURES
    # -----------------------------------------------------

    "raw_ppg_std":
        raw_std,

    "raw_ppg_range":
        raw_range,

    "filtered_ppg_std":
        analysis_std,

    "filtered_ppg_range":
        filtered_range,

    "pulse_amplitude":
        pulse_amplitude,

    "valid_interval_ratio":
        valid_ratio

}])

output_file = (
    "data/camera_ppg_features.csv"
)

features.to_csv(
    output_file,
    index=False
)

print("\nFeatures saved to:")
print(output_file)

print("\n========================================")
print("PROCESSING COMPLETE")
print("========================================")
