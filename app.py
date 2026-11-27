import streamlit as st
import joblib
import pandas as pd
import numpy as np
import subprocess
import sys
import os
import time
import threading
from pathlib import Path
from collections import deque

from scipy.signal import butter, filtfilt, find_peaks

# Mobile/browser camera
try:
    import av
    from streamlit_webrtc import webrtc_streamer
    WEBRTC_AVAILABLE = True
except ImportError:
    WEBRTC_AVAILABLE = False


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="CardioPPG",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "clinical_ensemble.pkl"
PPG_MODEL_PATH = BASE_DIR / "models" / "ppg_pattern_model.pkl"
FINGERTIP_MODEL_PATH = BASE_DIR / "models" / "fingertip_detector.pkl"

CAMERA_SCRIPT = BASE_DIR / "camera_ppg.py"
PROCESS_SCRIPT = BASE_DIR / "process_camera_ppg.py"
QUALITY_SCRIPT = BASE_DIR / "ppg_quality.py"

PPG_FEATURE_FILE = BASE_DIR / "data" / "camera_ppg_features.csv"


# =========================================================
# CLINICAL FEATURES
# =========================================================

FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal"
]


# =========================================================
# LOAD MODELS
# =========================================================

@st.cache_resource
def load_clinical_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_ppg_model():
    if PPG_MODEL_PATH.exists():
        return joblib.load(PPG_MODEL_PATH)
    return None


@st.cache_resource
def load_fingertip_model():
    if FINGERTIP_MODEL_PATH.exists():
        return joblib.load(FINGERTIP_MODEL_PATH)
    return None


clinical_model = load_clinical_model()
ppg_model = load_ppg_model()
fingertip_model = load_fingertip_model()


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
<style>

.stApp {
    background:
        linear-gradient(180deg, #f8fafc 0%, #eef4f8 100%);
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    padding: 35px;
    border-radius: 24px;
    background: linear-gradient(135deg, #ffffff 0%, #eef5ff 100%);
    border: 1px solid #dbe4ef;
    box-shadow: 0 8px 30px rgba(15, 23, 42, 0.06);
    margin-bottom: 28px;
}

.hero h1 {
    font-size: 44px;
    margin: 0;
    color: #0f172a;
}

.hero p {
    font-size: 17px;
    color: #64748b;
    margin-top: 8px;
}

.card {
    padding: 28px;
    border-radius: 20px;
    background: #ffffff;
    border: 1px solid #dbe4ef;
    box-shadow: 0 6px 24px rgba(15, 23, 42, 0.05);
    min-height: 210px;
}

.card h2 {
    color: #0f172a;
}

.card p {
    color: #64748b;
    line-height: 1.6;
}

.result {
    padding: 35px;
    border-radius: 24px;
    background: #ffffff;
    border: 2px solid #cbd5e1;
    text-align: center;
    box-shadow: 0 10px 35px rgba(15, 23, 42, 0.08);
}

.result-number {
    font-size: 64px;
    font-weight: 800;
    color: #0f172a;
    margin: 10px 0;
}

.risk-low,
.risk-moderate,
.risk-high {
    font-size: 27px;
    font-weight: 800;
}

.metric-card {
    padding: 22px;
    background: white;
    border: 1px solid #dbe4ef;
    border-radius: 18px;
    text-align: center;
}

.metric-value {
    font-size: 30px;
    font-weight: 700;
}

.metric-label {
    color: #64748b;
    font-size: 14px;
}

.warning-box {
    padding: 18px;
    border-radius: 14px;
    background: #fff7ed;
    border: 1px solid #fed7aa;
    color: #9a3412;
}

.info-box {
    padding: 18px;
    border-radius: 14px;
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    color: #1e40af;
}

.success-box {
    padding: 18px;
    border-radius: 14px;
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    color: #166534;
}

</style>
""",
    unsafe_allow_html=True
)


# =========================================================
# MOBILE PPG COLLECTOR
# =========================================================

class MobilePPGCollector:

    def __init__(self):
        self.lock = threading.Lock()
        self.samples = []
        self.times = []
        self.running = False

    def reset(self):
        with self.lock:
            self.samples = []
            self.times = []

    def add_sample(self, red_value):

        now = time.monotonic()

        with self.lock:

            self.samples.append(float(red_value))
            self.times.append(float(now))

            # Keep at most ~45 seconds
            if len(self.samples) > 1800:
                self.samples = self.samples[-1800:]
                self.times = self.times[-1800:]

    def get_data(self):

        with self.lock:

            return (
                np.array(self.times, dtype=float),
                np.array(self.samples, dtype=float)
            )


def mobile_video_callback(frame):

    img = frame.to_ndarray(format="bgr24")

    h, w = img.shape[:2]

    # Central region.
    # When the fingertip covers the camera,
    # this region should contain the finger illumination.
    y1 = int(h * 0.25)
    y2 = int(h * 0.75)

    x1 = int(w * 0.25)
    x2 = int(w * 0.75)

    roi = img[y1:y2, x1:x2]

    if roi.size > 0:

        # OpenCV frame is BGR.
        # Red channel = index 2.
        red_mean = np.mean(roi[:, :, 2])

        if st.session_state.get("mobile_collector") is not None:
            st.session_state["mobile_collector"].add_sample(red_mean)

    return frame


# =========================================================
# MOBILE PPG ANALYSIS
# =========================================================

def analyze_mobile_ppg():

    collector = st.session_state.get("mobile_collector")

    if collector is None:
        return None, "No PPG collector is available."

    timestamps, signal = collector.get_data()

    if len(signal) < 100:
        return None, "Not enough camera samples were collected."

    duration = timestamps[-1] - timestamps[0]

    if duration < 15:
        return None, (
            f"Only {duration:.1f} seconds were captured. "
            "Please capture at least 15–20 seconds."
        )

    # Estimate sampling rate
    dt = np.diff(timestamps)

    dt = dt[
        np.isfinite(dt) &
        (dt > 0.005) &
        (dt < 0.2)
    ]

    if len(dt) == 0:
        return None, "Could not determine camera sampling rate."

    fs = 1.0 / np.median(dt)

    # Remove first 2 seconds
    start_index = np.searchsorted(
        timestamps,
        timestamps[0] + 2.0
    )

    signal = signal[start_index:]
    timestamps = timestamps[start_index:]

    if len(signal) < 100:
        return None, "Not enough usable PPG samples."

    # Normalize
    signal = signal - np.mean(signal)

    # Bandpass 0.7–3.0 Hz
    nyquist = fs / 2.0

    low = 0.7 / nyquist
    high = 3.0 / nyquist

    if high >= 1:
        high = 0.95

    b, a = butter(
        3,
        [low, high],
        btype="band"
    )

    filtered = filtfilt(
        b,
        a,
        signal
    )

    # Peak detection
    min_distance = max(
        1,
        int(fs * 0.45)
    )

    prominence = max(
        np.std(filtered) * 0.20,
        1e-8
    )

    peaks, _ = find_peaks(
        filtered,
        distance=min_distance,
        prominence=prominence
    )

    if len(peaks) < 5:
        return None, (
            "Pulse detection failed. "
            "Cover the camera/flash completely with one fingertip "
            "and keep it steady."
        )

    peak_times = timestamps[peaks]

    rr = np.diff(peak_times)

    rr = rr[
        (rr >= 0.35) &
        (rr <= 1.5)
    ]

    if len(rr) < 4:
        return None, "Not enough reliable pulse intervals were detected."

    heart_rate = 60.0 / np.median(rr)

    # HRV
    sdnn = np.std(rr, ddof=1) if len(rr) > 1 else 0.0

    diff_rr = np.diff(rr)

    rmssd = (
        np.sqrt(np.mean(diff_rr ** 2))
        if len(diff_rr) > 0
        else 0.0
    )

    result = {
        "heart_rate": float(heart_rate),
        "sdnn": float(sdnn),
        "rmssd": float(rmssd),
        "std_ppg": float(np.std(filtered)),
        "min_ppg": float(np.min(filtered)),
        "max_ppg": float(np.max(filtered)),
        "num_peaks": int(len(peaks)),
        "duration": float(duration),
        "sampling_rate": float(fs),
        "signal": filtered,
    }

    return result, None


# =========================================================
# HEADER
# =========================================================

st.markdown(
    """
<div class="hero">

<h1>❤️ CardioPPG</h1>

<p>
AI-assisted cardiovascular screening using camera-based PPG
and clinical heart-disease risk prediction.
</p>

</div>
""",
    unsafe_allow_html=True
)


# =========================================================
# SESSION STATE
# =========================================================

if "screening_method" not in st.session_state:
    st.session_state.screening_method = None

if "camera_mode" not in st.session_state:
    st.session_state.camera_mode = None

if "mobile_collector" not in st.session_state:
    st.session_state.mobile_collector = MobilePPGCollector()

if "mobile_analyzed" not in st.session_state:
    st.session_state.mobile_analyzed = False


# =========================================================
# HOME OPTIONS
# =========================================================

if st.session_state.screening_method is None:

    st.markdown("## Choose your screening method")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
<div class="card">

<h2>🩸 Fingertip Scan</h2>

<p>
Capture a PPG signal using a webcam or phone camera.
The application calculates pulse and HRV features
and performs PPG screening.
</p>

</div>
""",
            unsafe_allow_html=True
        )

        if st.button(
            "🩸 Start Fingertip Scan",
            use_container_width=True,
            type="primary"
        ):

            st.session_state.screening_method = "fingertip"
            st.session_state.mobile_analyzed = False
            st.session_state.mobile_collector.reset()
            st.rerun()

    with col2:

        st.markdown(
            """
<div class="card">

<h2>📄 Medical Report</h2>

<p>
Upload a clinical report and enter or verify the required
clinical measurements. The trained ensemble model then
calculates the estimated heart-disease risk probability.
</p>

</div>
""",
            unsafe_allow_html=True
        )

        if st.button(
            "📄 Upload Medical Report",
            use_container_width=True
        ):

            st.session_state.screening_method = "report"
            st.rerun()


# =========================================================
# REPORT SCREEN
# =========================================================

if st.session_state.screening_method == "report":

    st.markdown("---")

    st.markdown("## 📄 Heart Disease Risk Prediction")

    st.markdown(
        """
<div class="info-box">

Upload the clinical report first. Then enter the values
that are actually available in the report.

The trained clinical ensemble will calculate
the estimated heart-disease risk probability.

</div>
""",
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload medical report image",
        type=["png", "jpg", "jpeg"],
        key="medical_report"
    )

    if uploaded_file:

        col_image, col_details = st.columns([1, 1])

        with col_image:

            st.image(
                uploaded_file,
                caption="Uploaded medical report",
                use_container_width=True
            )

        with col_details:

            st.success(
                "Medical report uploaded successfully."
            )

            st.markdown(
                """
**Important:** The model does not invent missing
clinical values. Enter the values from the report.
"""
            )

    st.markdown("---")

    st.markdown("### Clinical parameters")

    input_values = {}

    c1, c2, c3 = st.columns(3)

    with c1:

        input_values["age"] = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=50,
            step=1
        )

        input_values["sex"] = st.selectbox(
            "Sex",
            [0, 1],
            format_func=lambda x:
            "Female" if x == 0 else "Male"
        )

        input_values["cp"] = st.number_input(
            "Chest pain type (cp)",
            min_value=0,
            max_value=3,
            value=0,
            step=1
        )

        input_values["trestbps"] = st.number_input(
            "Resting blood pressure",
            min_value=50,
            max_value=250,
            value=120,
            step=1
        )

        input_values["chol"] = st.number_input(
            "Cholesterol",
            min_value=50,
            max_value=600,
            value=200,
            step=1
        )

    with c2:

        input_values["fbs"] = st.selectbox(
            "Fasting blood sugar > 120",
            [0, 1],
            format_func=lambda x:
            "No" if x == 0 else "Yes"
        )

        input_values["restecg"] = st.number_input(
            "Resting ECG",
            min_value=0,
            max_value=2,
            value=0,
            step=1
        )

        input_values["thalach"] = st.number_input(
            "Maximum heart rate",
            min_value=50,
            max_value=250,
            value=150,
            step=1
        )

        input_values["exang"] = st.selectbox(
            "Exercise-induced angina",
            [0, 1],
            format_func=lambda x:
            "No" if x == 0 else "Yes"
        )

    with c3:

        input_values["oldpeak"] = st.number_input(
            "ST depression (oldpeak)",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1
        )

        input_values["slope"] = st.number_input(
            "Slope",
            min_value=0,
            max_value=2,
            value=1,
            step=1
        )

        input_values["ca"] = st.number_input(
            "Major vessels (ca)",
            min_value=0,
            max_value=4,
            value=0,
            step=1
        )

        input_values["thal"] = st.number_input(
            "Thal",
            min_value=0,
            max_value=3,
            value=2,
            step=1
        )

    st.markdown("---")

    if st.button(
        "❤️ PREDICT HEART DISEASE RISK",
        use_container_width=True,
        type="primary"
    ):

        try:

            df = pd.DataFrame(
                [input_values],
                columns=FEATURES
            )

            prediction = int(
                clinical_model.predict(df)[0]
            )

            probability = float(
                clinical_model.predict_proba(df)[0][1]
            )

            percentage = probability * 100

            if percentage < 30:
                level = "LOW"
                level_class = "risk-low"

            elif percentage < 60:
                level = "MODERATE"
                level_class = "risk-moderate"

            else:
                level = "HIGH"
                level_class = "risk-high"

            st.markdown("---")

            st.markdown(
                """
<div class="result">

<div style="font-size:20px;color:#64748b;">
ESTIMATED HEART DISEASE RISK
</div>
""",
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
<div class="result-number">
{percentage:.1f}%
</div>

<div class="{level_class}">
{level} RISK
</div>
""",
                unsafe_allow_html=True
            )

            if prediction == 1:

                st.error(
                    "The ensemble model predicts a positive "
                    "heart-disease risk classification."
                )

            else:

                st.success(
                    "The ensemble model predicts a negative "
                    "heart-disease risk classification."
                )

            st.markdown(
                """
This is an experimental AI screening result
and is not a medical diagnosis.

</div>
""",
                unsafe_allow_html=True
            )

            st.markdown("### Prediction details")

            m1, m2, m3 = st.columns(3)

            with m1:

                st.markdown(
                    f"""
<div class="metric-card">

<div class="metric-value">
{percentage:.1f}%
</div>

<div class="metric-label">
Risk probability
</div>

</div>
""",
                    unsafe_allow_html=True
                )

            with m2:

                st.markdown(
                    f"""
<div class="metric-card">

<div class="metric-value">
{level}
</div>

<div class="metric-label">
Risk level
</div>

</div>
""",
                    unsafe_allow_html=True
                )

            with m3:

                prediction_text = (
                    "Positive"
                    if prediction == 1
                    else "Negative"
                )

                st.markdown(
                    f"""
<div class="metric-card">

<div class="metric-value">
{prediction_text}
</div>

<div class="metric-label">
Model classification
</div>

</div>
""",
                    unsafe_allow_html=True
                )

        except Exception as e:

            st.error(
                f"Prediction failed: {e}"
            )


# =========================================================
# FINGERTIP SCREEN
# =========================================================

if st.session_state.screening_method == "fingertip":

    st.markdown("---")

    st.markdown("## 🩸 Fingertip PPG Screening")

    st.markdown(
        """
<div class="info-box">

<strong>Choose how you want to capture PPG</strong>

<br><br>

<b>Desktop Webcam:</b>
uses your computer's camera through OpenCV.

<br><br>

<b>Mobile / Browser Camera:</b>
uses the camera of the phone or computer browser
through WebRTC.

</div>
""",
        unsafe_allow_html=True
    )

    camera_mode = st.radio(
        "Camera mode",
        [
            "💻 Desktop Webcam (OpenCV)",
            "📱 Mobile / Browser Camera (WebRTC)"
        ],
        horizontal=False
    )

    # =====================================================
    # DESKTOP MODE
    # =====================================================

    if camera_mode.startswith("💻"):

        st.markdown("### 💻 Desktop webcam")

        st.markdown(
            """
<div class="info-box">

Place one fingertip over the webcam.

Keep the finger steady during the 30-second recording.

</div>
""",
            unsafe_allow_html=True
        )

        if st.button(
            "📷 Start 30-Second Desktop Scan",
            use_container_width=True,
            type="primary"
        ):

            if not CAMERA_SCRIPT.exists():

                st.error(
                    f"Camera script not found: {CAMERA_SCRIPT}"
                )

            else:

                with st.spinner(
                    "Starting desktop camera..."
                ):

                    camera_result = subprocess.run(
                        [
                            sys.executable,
                            str(CAMERA_SCRIPT)
                        ],
                        cwd=str(BASE_DIR),
                        capture_output=True,
                        text=True
                    )

                if camera_result.returncode != 0:

                    st.error(
                        "Desktop camera capture failed."
                    )

                    if camera_result.stderr:
                        st.code(camera_result.stderr)

                else:

                    st.success(
                        "Desktop PPG recording completed."
                    )

                    if PROCESS_SCRIPT.exists():

                        with st.spinner(
                            "Processing PPG signal..."
                        ):

                            process_result = subprocess.run(
                                [
                                    sys.executable,
                                    str(PROCESS_SCRIPT)
                                ],
                                cwd=str(BASE_DIR),
                                capture_output=True,
                                text=True
                            )

                        if process_result.returncode != 0:

                            st.error(
                                "PPG processing failed."
                            )

                            if process_result.stderr:
                                st.code(process_result.stderr)

                        else:

                            st.success(
                                "PPG processing completed."
                            )

                    if QUALITY_SCRIPT.exists():

                        with st.spinner(
                            "Checking PPG quality..."
                        ):

                            quality_result = subprocess.run(
                                [
                                    sys.executable,
                                    str(QUALITY_SCRIPT)
                                ],
                                cwd=str(BASE_DIR),
                                capture_output=True,
                                text=True
                            )

                        if quality_result.stdout:
                            st.code(
                                quality_result.stdout
                            )

                    if PPG_FEATURE_FILE.exists():

                        try:

                            ppg_df = pd.read_csv(
                                PPG_FEATURE_FILE
                            )

                            if len(ppg_df) > 0:

                                row = ppg_df.iloc[-1]

                                st.markdown("---")
                                st.markdown("### ❤️ Desktop PPG Results")

                                c1, c2, c3, c4 = st.columns(4)

                                with c1:
                                    st.metric(
                                        "Heart Rate",
                                        f"{float(row['heart_rate']):.1f} BPM"
                                    )

                                with c2:
                                    st.metric(
                                        "SDNN",
                                        f"{float(row['sdnn']):.3f} s"
                                    )

                                with c3:
                                    st.metric(
                                        "RMSSD",
                                        f"{float(row['rmssd']):.3f} s"
                                    )

                                with c4:
                                    st.metric(
                                        "Detected Peaks",
                                        int(row["num_peaks"])
                                    )

                                if ppg_model is not None:

                                    ppg_features = [
                                        "heart_rate",
                                        "sdnn",
                                        "rmssd",
                                        "std_ppg",
                                        "min_ppg",
                                        "max_ppg",
                                        "num_peaks"
                                    ]

                                    if all(
                                        x in row.index
                                        for x in ppg_features
                                    ):

                                        ppg_input = pd.DataFrame(
                                            [[
                                                float(row[x])
                                                for x in ppg_features
                                            ]],
                                            columns=ppg_features
                                        )

                                        ppg_prediction = int(
                                            ppg_model.predict(
                                                ppg_input
                                            )[0]
                                        )

                                        if ppg_prediction == 1:
                                            st.warning(
                                                "PPG Pattern: UNUSUAL"
                                            )
                                        else:
                                            st.success(
                                                "PPG Pattern: NORMAL"
                                            )

                        except Exception as e:

                            st.error(
                                f"Could not read PPG features: {e}"
                            )

    # =====================================================
    # MOBILE / BROWSER MODE
    # =====================================================

    else:

        st.markdown("### 📱 Mobile / Browser camera")

        if not WEBRTC_AVAILABLE:

            st.error(
                "Mobile camera support is not installed."
            )

            st.code(
                "pip install streamlit-webrtc av"
            )

        else:

            st.markdown(
                """
<div class="info-box">

<b>Before starting:</b>

<br><br>

1. Allow camera permission when your browser asks.
2. Put ONE fingertip directly over the camera.
3. Cover the camera and flash area.
4. Keep your finger completely still.
5. Keep the camera running for about 30 seconds.
6. Press STOP when finished.
7. Then press ANALYZE PPG.

</div>
""",
                unsafe_allow_html=True
            )

            # Reset button
            if st.button(
                "🔄 Reset Mobile PPG Capture"
            ):

                st.session_state.mobile_collector.reset()
                st.session_state.mobile_analyzed = False
                st.rerun()

            # WebRTC camera
            webrtc_ctx = webrtc_streamer(
                key="cardioppg_mobile_camera",
                video_frame_callback=mobile_video_callback,
                media_stream_constraints={
                    "video": {
                        "facingMode": "environment"
                    },
                    "audio": False
                },
                async_processing=True,
                media_toggle_controls=False
            )

            timestamps, samples = (
                st.session_state.mobile_collector.get_data()
            )

            if len(samples) > 1:

                duration = (
                    timestamps[-1] - timestamps[0]
                )

                st.metric(
                    "PPG capture duration",
                    f"{duration:.1f} seconds"
                )

                st.progress(
                    min(duration / 30.0, 1.0)
                )

                if duration >= 30:

                    st.success(
                        "30-second capture target reached. "
                        "You can stop the camera and analyze the signal."
                    )

                else:

                    st.info(
                        f"Keep your fingertip steady for "
                        f"about {30 - duration:.0f} more seconds."
                    )

            st.markdown("---")

            if st.button(
                "❤️ ANALYZE MOBILE PPG",
                use_container_width=True,
                type="primary"
            ):

                with st.spinner(
                    "Analyzing camera PPG..."
                ):

                    result, error = analyze_mobile_ppg()

                if error:

                    st.error(error)

                else:

                    st.session_state.mobile_analyzed = True

                    st.markdown("### ❤️ Mobile PPG Results")

                    c1, c2, c3, c4 = st.columns(4)

                    with c1:

                        st.metric(
                            "Heart Rate",
                            f"{result['heart_rate']:.1f} BPM"
                        )

                    with c2:

                        st.metric(
                            "SDNN",
                            f"{result['sdnn']:.3f} s"
                        )

                    with c3:

                        st.metric(
                            "RMSSD",
                            f"{result['rmssd']:.3f} s"
                        )

                    with c4:

                        st.metric(
                            "Detected Peaks",
                            result["num_peaks"]
                        )

                    st.markdown("### Signal information")

                    m1, m2, m3 = st.columns(3)

                    with m1:
                        st.metric(
                            "Duration",
                            f"{result['duration']:.1f} s"
                        )

                    with m2:
                        st.metric(
                            "Sampling Rate",
                            f"{result['sampling_rate']:.1f} Hz"
                        )

                    with m3:
                        st.metric(
                            "Pulse Range",
                            f"{result['min_ppg']:.3f} – "
                            f"{result['max_ppg']:.3f}"
                        )

                    # -------------------------------------
                    # FINGERTIP MODEL
                    # -------------------------------------

                    if fingertip_model is not None:

                        fingertip_features = [
                            "heart_rate",
                            "sdnn",
                            "rmssd",
                            "std_ppg",
                            "min_ppg",
                            "max_ppg",
                            "num_peaks"
                        ]

                        fingertip_input = pd.DataFrame(
                            [[
                                result[x]
                                for x in fingertip_features
                            ]],
                            columns=fingertip_features
                        )

                        try:

                            fingertip_prediction = (
                                fingertip_model.predict(
                                    fingertip_input
                                )[0]
                            )

                            probabilities = (
                                fingertip_model.predict_proba(
                                    fingertip_input
                                )[0]
                            )

                            classes = list(
                                fingertip_model.classes_
                            )

                            if "fingertip" in classes:

                                fingertip_index = classes.index(
                                    "fingertip"
                                )

                                fingertip_probability = (
                                    probabilities[
                                        fingertip_index
                                    ] * 100
                                )

                                st.markdown(
                                    "### ☝️ Fingertip verification"
                                )

                                if (
                                    fingertip_prediction
                                    == "fingertip"
                                ):

                                    st.success(
                                        f"Fingertip detected "
                                        f"({fingertip_probability:.1f}% confidence)"
                                    )

                                else:

                                    st.warning(
                                        "The signal does not strongly "
                                        "match the trained fingertip pattern."
                                    )

                        except Exception as e:

                            st.warning(
                                f"Fingertip verification unavailable: {e}"
                            )

                    # -------------------------------------
                    # PPG PATTERN MODEL
                    # -------------------------------------

                    if ppg_model is not None:

                        ppg_features = [
                            "heart_rate",
                            "sdnn",
                            "rmssd",
                            "std_ppg",
                            "min_ppg",
                            "max_ppg",
                            "num_peaks"
                        ]

                        ppg_input = pd.DataFrame(
                            [[
                                result[x]
                                for x in ppg_features
                            ]],
                            columns=ppg_features
                        )

                        try:

                            ppg_prediction = int(
                                ppg_model.predict(
                                    ppg_input
                                )[0]
                            )

                            if ppg_prediction == 1:

                                st.warning(
                                    "PPG Pattern: UNUSUAL"
                                )

                            else:

                                st.success(
                                    "PPG Pattern: NORMAL"
                                )

                        except Exception as e:

                            st.warning(
                                f"PPG pattern analysis unavailable: {e}"
                            )

                    st.markdown(
                        """
<div class="warning-box">

<strong>Important</strong><br><br>

The current PPG model is a PPG-pattern anomaly model.
It is NOT a clinically validated heart-disease classifier.

The current trained clinical heart-disease ensemble requires
the 13 clinical variables available in the Medical Report
workflow.

</div>
""",
                        unsafe_allow_html=True
                    )


# =========================================================
# BACK BUTTON
# =========================================================

if st.session_state.screening_method is not None:

    st.markdown("---")

    if st.button("⬅ Back to Home"):

        st.session_state.screening_method = None
        st.session_state.camera_mode = None
        st.session_state.mobile_analyzed = False
        st.rerun()


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "CardioPPG • AI-assisted cardiovascular screening prototype"
)
