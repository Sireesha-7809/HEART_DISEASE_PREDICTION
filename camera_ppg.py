import cv2
import numpy as np
import pandas as pd
import time
import os

print("=" * 45)
print("CAMERA PPG - MULTI-ROI RGB CAPTURE")
print("=" * 45)

os.makedirs("data/camera_frames", exist_ok=True)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("\nERROR: Camera could not be opened.")
    exit(1)

print("\nCamera opened successfully!")

print("\nInstructions:")
print("1. Place your fingertip over the camera.")
print("2. Cover the camera/flash area properly.")
print("3. Keep your fingertip steady.")
print("4. Keep the fingertip inside the green box.")
print("5. Stay still for 30 seconds.")

print("\nStarting in 3 seconds...")
time.sleep(3)

print("\n========================================")
print("RECORDING STARTED")
print("========================================")

start_time = time.time()

timestamps = []

red_values = []
green_values = []
blue_values = []

frame_count = 0
last_saved_second = -1

# Store red values for 9 small ROIs
roi_history = [[] for _ in range(9)]

while True:

    ret, frame = cap.read()

    if not ret:
        print("\nERROR: Could not read camera frame.")
        break

    current_time = time.time()
    elapsed = current_time - start_time

    if elapsed >= 30:
        break

    height, width = frame.shape[:2]

    # ==========================================
    # LARGE CENTRAL ROI
    # ==========================================

    roi_size = int(min(height, width) * 0.40)

    center_x = width // 2
    center_y = height // 2

    x1 = center_x - roi_size // 2
    x2 = center_x + roi_size // 2

    y1 = center_y - roi_size // 2
    y2 = center_y + roi_size // 2

    roi = frame[y1:y2, x1:x2]

    roi_h, roi_w = roi.shape[:2]

    # ==========================================
    # DIVIDE ROI INTO 3 x 3 SMALL REGIONS
    # ==========================================

    small_w = roi_w // 3
    small_h = roi_h // 3

    current_red_values = []

    for row in range(3):

        for col in range(3):

            sx1 = col * small_w
            sx2 = (col + 1) * small_w

            sy1 = row * small_h
            sy2 = (row + 1) * small_h

            small_roi = roi[sy1:sy2, sx1:sx2]

            red_channel = small_roi[:, :, 2]

            mean_red = float(
                np.mean(red_channel)
            )

            roi_index = row * 3 + col

            roi_history[roi_index].append(
                mean_red
            )

            current_red_values.append(
                mean_red
            )

    # ==========================================
    # SELECT STRONGEST ROI
    # ==========================================

    roi_scores = []

    for values in roi_history:

        if len(values) >= 30:

            recent = np.array(
                values[-30:]
            )

            score = np.std(
                recent
            )

        else:

            score = 0

        roi_scores.append(score)

    best_roi = int(
        np.argmax(roi_scores)
    )

    selected_red = (
        current_red_values[best_roi]
    )

    # ==========================================
    # RGB FROM WHOLE CENTRAL ROI
    # ==========================================

    blue_channel = roi[:, :, 0]
    green_channel = roi[:, :, 1]
    red_channel = roi[:, :, 2]

    mean_red = float(
        np.mean(red_channel)
    )

    mean_green = float(
        np.mean(green_channel)
    )

    mean_blue = float(
        np.mean(blue_channel)
    )

    timestamps.append(elapsed)

    # Use strongest small ROI for PPG
    red_values.append(
        selected_red
    )

    # Keep whole-ROI RGB values
    green_values.append(
        mean_green
    )

    blue_values.append(
        mean_blue
    )

    # ==========================================
    # SAVE ONE FRAME PER SECOND
    # ==========================================

    second = int(elapsed)

    if second != last_saved_second:

        frame_path = (
            f"data/camera_frames/"
            f"frame_{frame_count:03d}.jpg"
        )

        cv2.imwrite(
            frame_path,
            frame
        )

        last_saved_second = second
        frame_count += 1

    # ==========================================
    # DISPLAY
    # ==========================================

    display = frame.copy()

    # Large ROI
    cv2.rectangle(
        display,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    # Draw 3 x 3 regions
    for row in range(3):

        for col in range(3):

            sx1 = x1 + col * small_w
            sx2 = x1 + (col + 1) * small_w

            sy1 = y1 + row * small_h
            sy2 = y1 + (row + 1) * small_h

            roi_index = row * 3 + col

            if roi_index == best_roi:

                cv2.rectangle(
                    display,
                    (sx1, sy1),
                    (sx2, sy2),
                    (0, 0, 255),
                    3
                )

            else:

                cv2.rectangle(
                    display,
                    (sx1, sy1),
                    (sx2, sy2),
                    (255, 255, 0),
                    1
                )

    cv2.putText(
        display,
        f"Recording: {elapsed:.1f} / 30 sec",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        display,
        "Keep fingertip inside green box",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        display,
        f"Selected ROI: {best_roi + 1}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )

    cv2.imshow(
        "Camera PPG - Multi ROI Capture",
        display
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):

        print(
            "\nRecording stopped by user."
        )

        break


cap.release()
cv2.destroyAllWindows()


# ==========================================
# CHECK DATA
# ==========================================

if len(timestamps) == 0:

    print(
        "\nERROR: No camera samples collected."
    )

    exit(1)


# ==========================================
# SAVE RGB DATA
# ==========================================

data = pd.DataFrame({

    "timestamp":
        timestamps,

    "red_intensity":
        red_values,

    "green_intensity":
        green_values,

    "blue_intensity":
        blue_values

})

data.to_csv(
    "data/camera_ppg_rgb_raw.csv",
    index=False
)


# ==========================================
# SAVE RED PPG
# ==========================================

red_data = pd.DataFrame({

    "timestamp":
        timestamps,

    "red_intensity":
        red_values

})

red_data.to_csv(
    "data/camera_ppg_raw.csv",
    index=False
)


# ==========================================
# RESULTS
# ==========================================

print("\n========================================")
print("MULTI-ROI CAMERA CAPTURE COMPLETE")
print("========================================")

print(
    f"Samples collected: "
    f"{len(data)}"
)

print(
    f"Recording duration: "
    f"{timestamps[-1]:.2f} seconds"
)

print("\nSELECTED RED PPG")

print(
    f"Mean: "
    f"{np.mean(red_values):.2f}"
)

print(
    f"STD : "
    f"{np.std(red_values):.2f}"
)

print(
    f"Min : "
    f"{np.min(red_values):.2f}"
)

print(
    f"Max : "
    f"{np.max(red_values):.2f}"
)

print(
    f"Range: "
    f"{np.max(red_values) - np.min(red_values):.2f}"
)

print("\nRGB DATA")

print(
    f"Green mean: "
    f"{np.mean(green_values):.2f}"
)

print(
    f"Blue mean : "
    f"{np.mean(blue_values):.2f}"
)

print("\nRGB data saved to:")
print(
    "data/camera_ppg_rgb_raw.csv"
)

print("\nRed PPG saved to:")
print(
    "data/camera_ppg_raw.csv"
)

print(
    f"\nCamera frames saved: "
    f"{frame_count}"
)

print(
    "Frames location:"
)

print(
    "data/camera_frames/"
)

print("\n========================================")
print("CAPTURE COMPLETE")
print("========================================")