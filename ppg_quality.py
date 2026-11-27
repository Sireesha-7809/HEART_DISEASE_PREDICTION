import pandas as pd
import numpy as np

from scipy.signal import butter, filtfilt, find_peaks


print("=" * 40)
print("CAMERA PPG SIGNAL QUALITY CHECK")
print("=" * 40)


# =========================================================
# LOAD CAMERA PPG
# =========================================================

df = pd.read_csv(
    "data/camera_ppg_raw.csv"
)

time = df["timestamp"].values
ppg = df["red_intensity"].values


duration = time[-1] - time[0]

fs = (
    len(ppg) - 1
) / duration


print(f"\nSamples: {len(ppg)}")
print(f"Duration: {duration:.2f} seconds")
print(f"Sampling rate: {fs:.2f} Hz")


# =========================================================
# REMOVE DC COMPONENT
# =========================================================

ppg_centered = (
    ppg - np.mean(ppg)
)


# =========================================================
# BANDPASS FILTER
# Same settings as process_camera_ppg.py
# =========================================================

low = 0.7
high = 3.0

nyquist = fs / 2


b, a = butter(
    3,
    [
        low / nyquist,
        high / nyquist
    ],
    btype="band"
)


filtered = filtfilt(
    b,
    a,
    ppg_centered
)


print("\nPPG filtering completed.")


# =========================================================
# IGNORE FIRST 5 SECONDS
# Same as process_camera_ppg.py
# =========================================================

ignore_seconds = 5.0

start = int(
    ignore_seconds * fs
)

signal = filtered[start:]

signal_time = time[start:]


print(
    f"Ignoring first {ignore_seconds:.1f} seconds"
)


# =========================================================
# WINDOW-BASED SIGNAL QUALITY
# Same approach as main processor
# =========================================================

window_size = 5.0

window_samples = int(
    window_size * fs
)

window_stds = []

window_ranges = []


print("\n========================================")
print("SIGNAL STRENGTH BY WINDOW")
print("========================================")


for start_index in range(
    0,
    len(signal),
    window_samples
):

    end_index = min(
        start_index + window_samples,
        len(signal)
    )

    window = signal[
        start_index:end_index
    ]

    if len(window) < int(
        2.0 * fs
    ):
        continue

    window_std = np.std(
        window
    )

    window_range = (
        np.max(window)
        - np.min(window)
    )

    window_stds.append(
        window_std
    )

    window_ranges.append(
        window_range
    )

    window_start_time = (
        ignore_seconds
        + start_index / fs
    )

    window_end_time = (
        ignore_seconds
        + end_index / fs
    )

    print(
        f"{window_start_time:4.1f} - "
        f"{window_end_time:4.1f} sec   "
        f"filtered STD = "
        f"{window_std:.4f}"
    )


# =========================================================
# CHECK WINDOWS
# =========================================================

if len(window_stds) == 0:

    print("\nERROR:")
    print("No usable PPG windows found.")

    print("\nSignal quality: POOR")

    sys_exit = 1

    raise SystemExit(sys_exit)


strongest_std = max(
    window_stds
)


minimum_accepted_std = (
    strongest_std * 0.40
)


print("\n========================================")
print("USABLE SIGNAL WINDOWS")
print("========================================")


print(
    f"Strongest window STD : "
    f"{strongest_std:.4f}"
)


print(
    f"Minimum accepted STD : "
    f"{minimum_accepted_std:.4f}"
)


usable_windows = []


for start_index in range(
    0,
    len(signal),
    window_samples
):

    end_index = min(
        start_index + window_samples,
        len(signal)
    )

    window = signal[
        start_index:end_index
    ]

    if len(window) < int(
        2.0 * fs
    ):
        continue

    window_std = np.std(
        window
    )

    window_start_time = (
        ignore_seconds
        + start_index / fs
    )

    window_end_time = (
        ignore_seconds
        + end_index / fs
    )

    if (
        window_std >=
        minimum_accepted_std
    ):

        usable_windows.append(
            (
                start_index,
                end_index
            )
        )

        print(
            f"{window_start_time:4.1f} - "
            f"{window_end_time:4.1f} sec   "
            f"STD = {window_std:.4f}"
        )


# =========================================================
# STOP IF SIGNAL IS TOO WEAK
# =========================================================

if len(usable_windows) == 0:

    print("\nNo sufficiently strong signal windows found.")

    print("\nSignal quality: POOR")

    raise SystemExit(1)


# =========================================================
# COMBINE USABLE WINDOWS
# Same approach as main processor
# =========================================================

usable_signal_parts = []

usable_time_parts = []


for start_index, end_index in usable_windows:

    usable_signal_parts.append(
        signal[
            start_index:end_index
        ]
    )

    usable_time_parts.append(
        signal_time[
            start_index:end_index
        ]
    )


analysis_signal = np.concatenate(
    usable_signal_parts
)

analysis_time = np.concatenate(
    usable_time_parts
)


# =========================================================
# PULSE DETECTION
# Same settings as process_camera_ppg.py
# =========================================================

analysis_std = np.std(
    analysis_signal
)


minimum_peak_distance = int(
    fs * 0.45
)


minimum_prominence = max(
    analysis_std * 0.25,
    0.01
)


peaks, _ = find_peaks(
    analysis_signal,
    distance=minimum_peak_distance,
    prominence=minimum_prominence
)


peak_times = analysis_time[
    peaks
]


# =========================================================
# PULSE INTERVALS
# =========================================================

intervals = np.diff(
    peak_times
)


valid_intervals = intervals[
    (intervals >= 0.40)
    &
    (intervals <= 1.43)
]


if len(intervals) > 0:

    valid_ratio = (
        len(valid_intervals)
        /
        len(intervals)
    )

else:

    valid_ratio = 0.0


# =========================================================
# QUALITY INDICATORS
# =========================================================

peak_count = len(
    peaks
)


signal_std = np.std(
    analysis_signal
)


analysis_duration = (
    analysis_time[-1]
    -
    analysis_time[0]
)


# =========================================================
# QUALITY SCORE
# =========================================================

score = 0


# Enough detected pulses

if peak_count >= 15:

    score += 1


# Most intervals valid

if valid_ratio >= 0.75:

    score += 1


# Enough recording duration

if duration >= 25:

    score += 1


# Reasonable signal strength

if signal_std >= 0.05:

    score += 1


# =========================================================
# FINAL QUALITY DECISION
# =========================================================

if peak_count < 15:

    quality = "POOR"

elif valid_ratio < 0.75:

    quality = "POOR"

elif signal_std < 0.05:

    quality = "POOR"

elif score >= 3:

    quality = "GOOD"

else:

    quality = "POOR"


# =========================================================
# DISPLAY RESULTS
# =========================================================

print("\n========================================")
print("SIGNAL QUALITY RESULTS")
print("========================================")


print(
    f"Detected peaks       : "
    f"{peak_count}"
)


print(
    f"Valid interval ratio : "
    f"{valid_ratio * 100:.1f}%"
)


print(
    f"Signal variation     : "
    f"{signal_std:.4f}"
)


print(
    f"Analysis duration    : "
    f"{analysis_duration:.2f} seconds"
)


print(
    f"Minimum peak distance: "
    f"{minimum_peak_distance / fs:.3f} seconds"
)


print(
    f"Peak prominence      : "
    f"{minimum_prominence:.4f}"
)


print(
    f"\nQuality score: "
    f"{score}/4"
)


print(
    f"Signal quality: "
    f"{quality}"
)


# =========================================================
# RECOMMENDATION
# =========================================================

print("\n========================================")
print("RECOMMENDATION")
print("========================================")


if quality == "GOOD":

    print(
        "PPG signal quality is acceptable."
    )

    print(
        "You can continue to PPG feature analysis."
    )

else:

    print(
        "PPG signal quality is poor."
    )

    print(
        "Please retake the measurement."
    )

    print(
        "Keep your fingertip steady"
    )

    print(
        "and cover the camera properly."
    )


print("\n========================================")
print("QUALITY CHECK COMPLETE")
print("========================================")