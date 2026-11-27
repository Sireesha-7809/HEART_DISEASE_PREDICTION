import streamlit as st
import pandas as pd
import numpy as np
import joblib
import cv2
import time
import threading
from pathlib import Path
from scipy.signal import butter, filtfilt, find_peaks

try:
    from streamlit_webrtc import webrtc_streamer, WebRtcMode
    WEBRTC_OK = True
except Exception:
    WEBRTC_OK = False

# ============================================================
# CONFIG
# ============================================================

st.set_page_config(
    page_title="Heart Disease Risk Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE = Path(__file__).resolve().parent
MODELS = BASE / "models"

CLINICAL_MODEL = MODELS / "clinical_ensemble.pkl"
FINGERTIP_MODEL = MODELS / "fingertip_detector.pkl"
PPG_MODEL = MODELS / "ppg_pattern_model.pkl"

CLINICAL_FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

st.markdown("""
<style>
.main-title {
    font-size: 42px;
    font-weight: 800;
    text-align: center;
    margin-bottom: 8px;
}
.sub-title {
    text-align: center;
    color: #666;
    font-size: 17px;
    margin-bottom: 28px;
}
.card {
    padding: 24px;
    border-radius: 18px;
    border: 1px solid #ddd;
    background: rgba(255,255,255,0.04);
    margin-bottom: 18px;
}
.result {
    padding: 28px;
    border-radius: 18px;
    border: 2px solid #ddd;
    text-align: center;
}
.big {
    font-size: 38px;
    font-weight: 800;
}
.small {
    color: #666;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# MODEL LOADERS
# ============================================================

@st.cache_resource
def load_clinical_model():
    if not CLINICAL_MODEL.exists():
        return None
    return joblib.load(CLINICAL_MODEL)

@st.cache_resource
def load_fingertip_model():
    if not FINGERTIP_MODEL.exists():
        return None
    return joblib.load(FINGERTIP_MODEL)

@st.cache_resource
def load_ppg_model():
    if not PPG_MODEL.exists():
        return None
    return joblib.load(PPG_MODEL)

clinical_model = load_clinical_model()
fingertip_model = load_fingertip_model()
ppg_model = load_ppg_model()

# ============================================================
# MOBILE COLLECTOR
# IMPORTANT:
# This object is NOT stored/accessed through st.session_state
# inside the WebRTC worker thread.
# ============================================================

class MobilePPGCollector:
    def __init__(self):
        self.lock = threading.Lock()
        self.samples = []
        self.times = []
        self.active = False

    def reset(self):
        with self.lock:
            self.samples.clear()
            self.times.clear()
            self.active = True

    def stop(self):
        with self.lock:
            self.active = False

    def add_sample(self, value):
        if not np.isfinite(value):
            return
        with self.lock:
            self.samples.append(float(value))
            self.times.append(time.monotonic())

            # Keep at most ~80 seconds at 30 fps
            if len(self.samples) > 2400:
                self.samples = self.samples[-2400:]
                self.times = self.times[-2400:]

    def get_data(self):
        with self.lock:
            return (
                np.asarray(self.times, dtype=float).copy(),
                np.asarray(self.samples, dtype=float).copy()
            )

    def count(self):
        with self.lock:
            return len(self.samples)

    def duration(self):
        with self.lock:
            if len(self.times) < 2:
                return 0.0
            return float(self.times[-1] - self.times[0])

# ============================================================
# WEBRTC CALLBACK
# ============================================================

def make_mobile_video_callback(collector):
    def mobile_video_callback(frame):
        """
        Runs in the WebRTC worker thread.

        The callback only uses the collector captured in its closure.
        It does not call any Streamlit API.
        """
        try:
            img = frame.to_ndarray(format="bgr24")

            if img is None or img.size == 0:
                return frame

            h, w = img.shape[:2]

            # Central 60% region.
            y1 = int(h * 0.20)
            y2 = int(h * 0.80)
            x1 = int(w * 0.20)
            x2 = int(w * 0.80)

            roi = img[y1:y2, x1:x2]

            if roi.size == 0:
                return frame

            red = roi[:, :, 2].astype(np.float32)
            red_value = float(np.median(red))

            if np.isfinite(red_value):
                collector.add_sample(red_value)

            return frame

        except Exception:
            return frame

    return mobile_video_callback

# ============================================================
# SIGNAL PROCESSING
# ============================================================

def bandpass_filter(signal, fs, low=0.7, high=3.0):
    if len(signal) < 20:
        raise ValueError("Not enough signal samples.")

    nyq = fs / 2.0
    high = min(high, nyq * 0.90)

    if high <= low:
        raise ValueError("Invalid sampling frequency.")

    b, a = butter(3, [low / nyq, high / nyq], btype="band")

    padlen = min(3 * max(len(a), len(b)), len(signal) - 1)

    if padlen < 3:
        return signal

    return filtfilt(b, a, signal, padlen=padlen)


def calculate_ppg_features(timestamps, samples):
    if len(samples) < 100:
        return None, "Not enough camera samples were collected."

    order = np.argsort(timestamps)
    t = timestamps[order]
    x = samples[order]

    # Remove duplicate timestamps
    keep = np.r_[True, np.diff(t) > 0]
    t = t[keep]
    x = x[keep]

    if len(x) < 100:
        return None, "Not enough unique camera samples were collected."

    duration = float(t[-1] - t[0])

    if duration < 8:
        return None, f"Camera recording is too short ({duration:.1f}s). Record for at least 15 seconds."

    fs = (len(x) - 1) / duration

    if fs < 8:
        return None, f"Camera frame rate is too low ({fs:.1f} FPS). Keep the camera preview running."

    # Remove slow baseline
    x = x.astype(float)
    x = x - np.median(x)

    # Use the last 25 seconds if longer
    if duration > 30:
        start = t[-1] - 30
        idx = t >= start
        t = t[idx]
        x = x[idx]
        duration = float(t[-1] - t[0])
        fs = (len(x) - 1) / duration

    try:
        filtered = bandpass_filter(x, fs)
    except Exception as e:
        return None, f"PPG filtering failed: {e}"

    # Dynamic peak distance: 0.45 sec corresponds to max ~133 BPM.
    distance = max(2, int(fs * 0.45))

    prominence = max(np.std(filtered) * 0.25, 1e-8)

    peaks, properties = find_peaks(
        filtered,
        distance=distance,
        prominence=prominence
    )

    if len(peaks) < 4:
        return None, "Could not detect enough pulse peaks. Cover the camera lens fully with your fingertip and keep still."

    peak_times = t[peaks]
    intervals = np.diff(peak_times)

    intervals = intervals[
        (intervals >= 0.45) &
        (intervals <= 1.50)
    ]

    if len(intervals) < 3:
        return None, "Pulse signal quality is too low. Keep your fingertip still and cover the camera lens."

    heart_rate = 60.0 / np.median(intervals)

    sdnn = float(np.std(intervals, ddof=1)) if len(intervals) > 1 else 0.0

    successive_diff = np.diff(intervals)
    rmssd = (
        float(np.sqrt(np.mean(successive_diff ** 2)))
        if len(successive_diff)
        else 0.0
    )

    pulse_std = float(np.std(filtered))
    pulse_min = float(np.min(filtered))
    pulse_max = float(np.max(filtered))

    features = {
        "heart_rate": heart_rate,
        "sdnn": sdnn,
        "rmssd": rmssd,
        "std_ppg": pulse_std,
        "min_ppg": pulse_min,
        "max_ppg": pulse_max,
        "num_peaks": int(len(peaks)),
        "sampling_rate": float(fs),
        "duration": float(duration),
    }

    return features, None


def predict_ppg_pattern(features):
    if ppg_model is None:
        return "UNAVAILABLE"

    names = [
        "heart_rate",
        "sdnn",
        "rmssd",
        "std_ppg",
        "min_ppg",
        "max_ppg",
        "num_peaks",
    ]

    row = pd.DataFrame([[features[n] for n in names]], columns=names)

    try:
        pred = int(ppg_model.predict(row)[0])
        return "NORMAL" if pred == 1 else "UNUSUAL"
    except Exception:
        return "UNAVAILABLE"

# ============================================================
# CLINICAL PREDICTION
# ============================================================

def predict_clinical(values):
    if clinical_model is None:
        raise FileNotFoundError(
            "models/clinical_ensemble.pkl was not found."
        )

    row = pd.DataFrame([[values[c] for c in CLINICAL_FEATURES]],
                       columns=CLINICAL_FEATURES)

    pred = int(clinical_model.predict(row)[0])

    if hasattr(clinical_model, "predict_proba"):
        probability = float(clinical_model.predict_proba(row)[0, 1])
    else:
        probability = float(pred)

    if probability < 0.30:
        level = "LOW"
    elif probability < 0.60:
        level = "MODERATE"
    else:
        level = "HIGH"

    return pred, probability, level

# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">❤️ Heart Disease Risk Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">AI-assisted screening using fingertip PPG or clinical medical information</div>',
    unsafe_allow_html=True
)

# ============================================================
# MAIN MENU
# ============================================================

if "page" not in st.session_state:
    st.session_state.page = "home"

if st.session_state.page == "home":

    st.markdown("### Choose how you want to check your risk")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="card">
        <h2>🩸 Fingertip Scan</h2>
        <p>Use your camera to capture a pulse/PPG signal.</p>
        <p class="small">Works with desktop webcam and mobile browser camera.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🩸 Start Fingertip Scan", use_container_width=True):
            st.session_state.page = "fingertip"
            st.rerun()

    with col2:
        st.markdown("""
        <div class="card">
        <h2>📄 Medical Report</h2>
        <p>Upload a medical report and enter the required clinical values.</p>
        <p class="small">The clinical ensemble produces the risk estimate.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("📄 Use Medical Report", use_container_width=True):
            st.session_state.page = "report"
            st.rerun()

    st.info(
        "For the fingertip option, place one fingertip directly over the rear camera "
        "and keep it still during recording."
    )

# ============================================================
# FINGERTIP PAGE
# ============================================================

elif st.session_state.page == "fingertip":

    if st.button("← Back"):
        MOBILE_COLLECTOR.stop()
        st.session_state.page = "home"
        st.rerun()

    st.title("🩸 Fingertip PPG Scan")

    st.markdown("""
    **For mobile:** allow camera permission, then place your fingertip completely
    over the rear camera lens. Keep gentle, steady pressure and do not move.

    **For desktop:** allow webcam permission and place your fingertip in front of
    the webcam.
    """)

    mode = st.radio(
        "Choose camera",
        ["📱 Mobile browser camera", "🖥️ Desktop webcam"],
        horizontal=True
    )

    # --------------------------------------------------------
    # MOBILE
    # --------------------------------------------------------

    if mode == "📱 Mobile browser camera":

        if not WEBRTC_OK:
            st.error(
                "streamlit-webrtc is not installed. Add streamlit-webrtc and av to requirements.txt."
            )
        else:

            st.markdown("### Step 1 — Start the camera")

            st.warning(
                "After starting the camera, keep your fingertip over the camera "
                "for about 20–30 seconds."
            )

            if "mobile_collector" not in st.session_state:
                st.session_state.mobile_collector = MobilePPGCollector()

            mobile_collector = st.session_state.mobile_collector

            if st.button("🔄 Clear previous mobile samples"):
                mobile_collector.reset()
                st.rerun()

            # Capture the per-session collector in the callback closure.
            mobile_video_callback = make_mobile_video_callback(mobile_collector)

            webrtc_ctx = webrtc_streamer(
                key="cardioppg_mobile_camera_v3",
                mode=WebRtcMode.SENDRECV,
                video_frame_callback=mobile_video_callback,
                rtc_configuration={
                    "iceServers": [
                        {"urls": ["stun:stun.l.google.com:19302"]}
                    ]
                },
                media_stream_constraints={
                    "video": {
                        "facingMode": {"ideal": "environment"},
                        "width": {"ideal": 640},
                        "height": {"ideal": 480},
                    },
                    "audio": False,
                },
                async_processing=True,
            )

            count = mobile_collector.count()
            duration = mobile_collector.duration()

            if webrtc_ctx.state.playing and count == 0:
                st.info(
                    "Camera connection is active, but no frames have reached the server yet. "
                    "Keep the preview running for a few seconds."
                )

            st.markdown("### Camera status")

            c1, c2, c3 = st.columns(3)

            with c1:
                st.metric("Samples received", count)

            with c2:
                st.metric("Recorded time", f"{duration:.1f} s")

            with c3:
                if count > 0:
                    fps = count / max(duration, 0.001)
                    st.metric("Approx FPS", f"{fps:.1f}")
                else:
                    st.metric("Approx FPS", "0")

            if count == 0:
                st.error(
                    "No frames have reached the PPG collector yet. "
                    "Make sure camera permission is allowed and the camera preview "
                    "is running."
                )
            elif count < 100:
                st.info("Camera connected. Continue recording...")
            else:
                st.success("Camera samples are being received.")

            st.markdown("### Step 2 — Analyze")

            if st.button(
                "🔬 Analyze Mobile PPG",
                type="primary",
                use_container_width=True,
            ):

                timestamps, samples = mobile_collector.get_data()

                features, error = calculate_ppg_features(
                    timestamps,
                    samples
                )

                if error:
                    st.error(error)
                else:
                    pattern = predict_ppg_pattern(features)

                    st.success("PPG analysis completed.")

                    a, b, c = st.columns(3)

                    with a:
                        st.metric(
                            "Heart rate",
                            f"{features['heart_rate']:.1f} BPM"
                        )

                    with b:
                        st.metric(
                            "SDNN",
                            f"{features['sdnn']:.3f} s"
                        )

                    with c:
                        st.metric(
                            "RMSSD",
                            f"{features['rmssd']:.3f} s"
                        )

                    st.markdown("### PPG result")

                    if pattern == "NORMAL":
                        st.success("PPG Pattern: NORMAL")
                    elif pattern == "UNUSUAL":
                        st.warning("PPG Pattern: UNUSUAL")
                    else:
                        st.info("PPG Pattern: UNAVAILABLE")

                    st.info(
                        "This PPG pattern result is not the same as a clinical "
                        "heart-disease diagnosis."
                    )

    # --------------------------------------------------------
    # DESKTOP
    # --------------------------------------------------------

    else:

        st.markdown("### Desktop webcam")

        st.info(
            "Click Start. Put your fingertip over the webcam and keep it still "
            "for approximately 20–30 seconds."
        )

        if "desktop_running" not in st.session_state:
            st.session_state.desktop_running = False

        if not st.session_state.desktop_running:

            if st.button(
                "▶ Start Desktop Camera",
                type="primary",
                use_container_width=True
            ):
                st.session_state.desktop_running = True
                st.rerun()

        else:

            if st.button(
                "⏹ Stop Desktop Camera",
                use_container_width=True
            ):
                st.session_state.desktop_running = False
                st.rerun()

            camera_placeholder = st.empty()
            status_placeholder = st.empty()

            cap = cv2.VideoCapture(0)

            if not cap.isOpened():
                st.error(
                    "Could not open the desktop webcam. "
                    "Close other applications using the camera and try again."
                )
            else:

                samples = []
                timestamps = []

                start = time.monotonic()

                while st.session_state.desktop_running:

                    ok, frame = cap.read()

                    if not ok:
                        break

                    h, w = frame.shape[:2]

                    y1 = int(h * 0.20)
                    y2 = int(h * 0.80)
                    x1 = int(w * 0.20)
                    x2 = int(w * 0.80)

                    roi = frame[y1:y2, x1:x2]

                    if roi.size > 0:
                        red = roi[:, :, 2].astype(float)
                        value = float(np.median(red))

                        samples.append(value)
                        timestamps.append(time.monotonic())

                    display = frame.copy()

                    cv2.rectangle(
                        display,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    elapsed = time.monotonic() - start

                    cv2.putText(
                        display,
                        f"Recording: {elapsed:.1f}s",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )

                    camera_placeholder.image(
                        cv2.cvtColor(display, cv2.COLOR_BGR2RGB),
                        channels="RGB",
                        use_container_width=True
                    )

                    status_placeholder.write(
                        f"Samples collected: {len(samples)} | "
                        f"Time: {elapsed:.1f}s"
                    )

                    if elapsed >= 25:
                        break

                    time.sleep(0.02)

                cap.release()

                if len(samples) < 100:
                    st.error(
                        f"Only {len(samples)} camera samples were collected. "
                        "Try again and keep your fingertip over the webcam."
                    )
                else:

                    features, error = calculate_ppg_features(
                        np.asarray(timestamps),
                        np.asarray(samples)
                    )

                    if error:
                        st.error(error)
                    else:

                        pattern = predict_ppg_pattern(features)

                        st.success("Desktop PPG analysis completed.")

                        a, b, c = st.columns(3)

                        with a:
                            st.metric(
                                "Heart rate",
                                f"{features['heart_rate']:.1f} BPM"
                            )

                        with b:
                            st.metric(
                                "SDNN",
                                f"{features['sdnn']:.3f} s"
                            )

                        with c:
                            st.metric(
                                "RMSSD",
                                f"{features['rmssd']:.3f} s"
                            )

                        if pattern == "NORMAL":
                            st.success("PPG Pattern: NORMAL")
                        elif pattern == "UNUSUAL":
                            st.warning("PPG Pattern: UNUSUAL")
                        else:
                            st.info("PPG Pattern: UNAVAILABLE")

                        st.info(
                            "The PPG pattern model identifies signal-pattern "
                            "anomalies. It is not a medically validated "
                            "heart-disease probability model."
                        )

                st.session_state.desktop_running = False

# ============================================================
# MEDICAL REPORT PAGE
# ============================================================

elif st.session_state.page == "report":

    if st.button("← Back"):
        st.session_state.page = "home"
        st.rerun()

    st.title("📄 Medical Report")

    st.write(
        "Upload the report image for reference, then enter the 13 values "
        "used by the clinical ensemble."
    )

    uploaded = st.file_uploader(
        "Upload medical report",
        type=["png", "jpg", "jpeg", "webp"]
    )

    if uploaded is not None:
        st.image(
            uploaded,
            caption="Uploaded medical report",
            use_container_width=True
        )

    st.markdown("### Clinical values")

    c1, c2, c3 = st.columns(3)

    with c1:
        age = st.number_input("Age", min_value=1, max_value=120, value=50)
        sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female (0)" if x == 0 else "Male (1)")
        cp = st.selectbox("Chest pain type (cp)", [0, 1, 2, 3])
        trestbps = st.number_input("Resting blood pressure", min_value=50, max_value=250, value=120)
        chol = st.number_input("Cholesterol", min_value=50, max_value=700, value=200)

    with c2:
        fbs = st.selectbox("Fasting blood sugar", [0, 1])
        restecg = st.selectbox("Resting ECG", [0, 1, 2])
        thalach = st.number_input("Maximum heart rate", min_value=50, max_value=250, value=150)
        exang = st.selectbox("Exercise-induced angina", [0, 1])
        oldpeak = st.number_input("ST depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)

    with c3:
        slope = st.selectbox("Slope", [0, 1, 2])
        ca = st.selectbox("Major vessels (ca)", [0, 1, 2, 3])
        thal = st.selectbox("Thal", [0, 1, 2, 3])

    if st.button(
        "❤️ Predict Heart Disease Risk",
        type="primary",
        use_container_width=True
    ):

        values = {
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal,
        }

        try:
            pred, probability, level = predict_clinical(values)

            st.markdown("---")

            st.markdown(
                '<div class="result">',
                unsafe_allow_html=True
            )

            st.markdown(
                "### ESTIMATED HEART DISEASE RISK"
            )

            st.markdown(
                f'<div class="big">{probability * 100:.1f}%</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f"### {level} RISK"
            )

            if pred == 1:
                st.warning(
                    "The clinical model classified this input as higher-risk."
                )
            else:
                st.success(
                    "The clinical model classified this input as lower-risk."
                )

            st.markdown("</div>", unsafe_allow_html=True)

            st.info(
                "This is an AI model estimate based on the entered clinical "
                "values, not a medical diagnosis."
            )

        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")
st.caption(
    "Heart Disease Risk Prediction • Clinical ensemble + camera PPG analysis"
)
