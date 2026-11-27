import streamlit as st
import pandas as pd
import numpy as np
import joblib
import cv2
import time
import threading

from pathlib import Path
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import skew, kurtosis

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

# NEW supervised PPG model
PPG_MODEL = MODELS / "ppg_cardiovascular_model.pkl"


CLINICAL_FEATURES = [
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
    "thal",
]


# These are the 16 features used by the latest
# PPG cardiovascular model.
PPG_FEATURES = [
    "heart_rate",
    "sdnn",
    "rmssd",
    "std_ppg",
    "min_ppg",
    "max_ppg",
    "ppg_range",
    "pulse_amplitude",
    "pulse_amplitude_std",
    "rr_mean",
    "rr_std",
    "rr_cv",
    "num_peaks",
    "signal_energy",
    "ppg_skew",
    "ppg_kurtosis",
]


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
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

.ppg-result {
    padding: 25px;
    border-radius: 18px;
    border: 2px solid #ddd;
    margin-top: 15px;
    margin-bottom: 20px;
}

</style>
""",
    unsafe_allow_html=True,
)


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
# MOBILE PPG COLLECTOR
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

            if len(self.samples) > 2400:

                self.samples = self.samples[-2400:]
                self.times = self.times[-2400:]

    def get_data(self):

        with self.lock:

            return (
                np.asarray(
                    self.times,
                    dtype=float
                ).copy(),

                np.asarray(
                    self.samples,
                    dtype=float
                ).copy()
            )

    def count(self):

        with self.lock:
            return len(self.samples)

    def duration(self):

        with self.lock:

            if len(self.times) < 2:
                return 0.0

            return float(
                self.times[-1] -
                self.times[0]
            )


# ============================================================
# MOBILE WEBRTC CALLBACK
# ============================================================

def make_mobile_video_callback(collector):

    def mobile_video_callback(frame):

        try:

            img = frame.to_ndarray(
                format="bgr24"
            )

            if img is None or img.size == 0:
                return frame

            h, w = img.shape[:2]

            y1 = int(h * 0.20)
            y2 = int(h * 0.80)

            x1 = int(w * 0.20)
            x2 = int(w * 0.80)

            roi = img[
                y1:y2,
                x1:x2
            ]

            if roi.size == 0:
                return frame

            red = roi[
                :,
                :,
                2
            ].astype(np.float32)

            red_value = float(
                np.median(red)
            )

            if np.isfinite(red_value):

                collector.add_sample(
                    red_value
                )

            return frame

        except Exception:

            return frame

    return mobile_video_callback


# ============================================================
# PPG FILTER
# ============================================================

def bandpass_filter(
    signal,
    fs,
    low=0.7,
    high=3.0
):

    if len(signal) < 20:

        raise ValueError(
            "Not enough signal samples."
        )

    nyq = fs / 2.0

    high = min(
        high,
        nyq * 0.90
    )

    if high <= low:

        raise ValueError(
            "Invalid sampling frequency."
        )

    b, a = butter(
        3,
        [
            low / nyq,
            high / nyq
        ],
        btype="band"
    )

    padlen = min(
        3 * max(
            len(a),
            len(b)
        ),
        len(signal) - 1
    )

    if padlen < 3:

        return signal

    return filtfilt(
        b,
        a,
        signal,
        padlen=padlen
    )


# ============================================================
# PPG FEATURE EXTRACTION
# ============================================================

def calculate_ppg_features(
    timestamps,
    samples
):

    if len(samples) < 100:

        return None, (
            "Not enough camera samples were collected."
        )

    order = np.argsort(
        timestamps
    )

    t = timestamps[order]
    x = samples[order]

    keep = np.r_[
        True,
        np.diff(t) > 0
    ]

    t = t[keep]
    x = x[keep]

    if len(x) < 100:

        return None, (
            "Not enough unique camera samples were collected."
        )

    duration = float(
        t[-1] - t[0]
    )

    if duration < 8:

        return None, (
            f"Camera recording is too short "
            f"({duration:.1f}s). Record for at least 15 seconds."
        )

    fs = (
        len(x) - 1
    ) / duration

    if fs < 8:

        return None, (
            f"Camera frame rate is too low "
            f"({fs:.1f} FPS). Keep the camera preview running."
        )

    x = x.astype(float)

    # Remove DC component
    x = x - np.median(x)

    # Keep most recent 30 seconds
    if duration > 30:

        start = t[-1] - 30

        idx = t >= start

        t = t[idx]
        x = x[idx]

        duration = float(
            t[-1] - t[0]
        )

        fs = (
            len(x) - 1
        ) / duration

    try:

        filtered = bandpass_filter(
            x,
            fs
        )

    except Exception as e:

        return None, (
            f"PPG filtering failed: {e}"
        )

    # --------------------------------------------------------
    # Peak detection
    # --------------------------------------------------------

    distance = max(
        2,
        int(fs * 0.45)
    )

    prominence = max(
        np.std(filtered) * 0.25,
        1e-8
    )

    peaks, properties = find_peaks(
        filtered,
        distance=distance,
        prominence=prominence
    )

    if len(peaks) < 4:

        return None, (
            "Could not detect enough pulse peaks. "
            "Cover the camera lens fully with your fingertip "
            "and keep still."
        )

    peak_times = t[peaks]

    intervals = np.diff(
        peak_times
    )

    intervals = intervals[
        (intervals >= 0.45) &
        (intervals <= 1.50)
    ]

    if len(intervals) < 3:

        return None, (
            "Pulse signal quality is too low. "
            "Keep your fingertip still and cover the camera lens."
        )

    # --------------------------------------------------------
    # HR / HRV
    # --------------------------------------------------------

    heart_rate = (
        60.0 /
        np.median(intervals)
    )

    sdnn = (

        float(
            np.std(
                intervals,
                ddof=1
            )
        )

        if len(intervals) > 1
        else 0.0
    )

    successive_diff = np.diff(
        intervals
    )

    rmssd = (

        float(
            np.sqrt(
                np.mean(
                    successive_diff ** 2
                )
            )
        )

        if len(successive_diff)
        else 0.0
    )

    # --------------------------------------------------------
    # PPG morphology
    # --------------------------------------------------------

    pulse_std = float(
        np.std(filtered)
    )

    pulse_min = float(
        np.min(filtered)
    )

    pulse_max = float(
        np.max(filtered)
    )

    ppg_range = (
        pulse_max -
        pulse_min
    )

    # Pulse amplitudes at detected peaks
    if len(peaks) >= 2:

        peak_values = filtered[
            peaks
        ]

        pulse_amplitudes = (
            peak_values -
            np.median(filtered)
        )

        pulse_amplitude = float(
            np.mean(
                np.abs(
                    pulse_amplitudes
                )
            )
        )

        pulse_amplitude_std = float(
            np.std(
                pulse_amplitudes
            )
        )

    else:

        pulse_amplitude = 0.0
        pulse_amplitude_std = 0.0

    # --------------------------------------------------------
    # RR features
    # --------------------------------------------------------

    rr_mean = float(
        np.mean(intervals)
    )

    rr_std = float(
        np.std(
            intervals,
            ddof=1
        )
    ) if len(intervals) > 1 else 0.0

    rr_cv = (

        float(
            rr_std /
            rr_mean
        )

        if rr_mean > 0
        else 0.0
    )

    # --------------------------------------------------------
    # Signal statistics
    # --------------------------------------------------------

    signal_energy = float(
        np.mean(
            filtered ** 2
        )
    )

    try:

        ppg_skew = float(
            skew(filtered)
        )

    except Exception:

        ppg_skew = 0.0

    try:

        ppg_kurtosis = float(
            kurtosis(
                filtered
            )
        )

    except Exception:

        ppg_kurtosis = 0.0

    # --------------------------------------------------------
    # FINAL FEATURE DICTIONARY
    # --------------------------------------------------------

    features = {

        "heart_rate":
            float(heart_rate),

        "sdnn":
            float(sdnn),

        "rmssd":
            float(rmssd),

        "std_ppg":
            float(pulse_std),

        "min_ppg":
            float(pulse_min),

        "max_ppg":
            float(pulse_max),

        "ppg_range":
            float(ppg_range),

        "pulse_amplitude":
            float(pulse_amplitude),

        "pulse_amplitude_std":
            float(pulse_amplitude_std),

        "rr_mean":
            float(rr_mean),

        "rr_std":
            float(rr_std),

        "rr_cv":
            float(rr_cv),

        "num_peaks":
            int(len(peaks)),

        "signal_energy":
            float(signal_energy),

        "ppg_skew":
            float(ppg_skew),

        "ppg_kurtosis":
            float(ppg_kurtosis),

        "sampling_rate":
            float(fs),

        "duration":
            float(duration),
    }

    return features, None


# ============================================================
# PPG MODEL HELPER
# ============================================================

def get_ppg_estimator(model_object):

    """
    Supports either:
      1. a directly saved sklearn model
      2. a dictionary containing the model
    """

    if model_object is None:
        return None

    # Direct sklearn estimator
    if hasattr(
        model_object,
        "predict"
    ):

        return model_object

    # Common dictionary formats
    if isinstance(
        model_object,
        dict
    ):

        possible_keys = [
            "model",
            "classifier",
            "estimator",
            "ensemble",
            "pipeline"
        ]

        for key in possible_keys:

            if key in model_object:

                candidate = (
                    model_object[key]
                )

                if hasattr(
                    candidate,
                    "predict"
                ):

                    return candidate

    return None


# ============================================================
# PPG CARDIOVASCULAR PREDICTION
# ============================================================

def predict_ppg_cardiovascular(
    features
):

    if ppg_model is None:

        raise FileNotFoundError(
            "models/ppg_cardiovascular_model.pkl "
            "was not found."
        )

    estimator = get_ppg_estimator(
        ppg_model
    )

    if estimator is None:

        raise ValueError(
            "The PPG model file does not contain "
            "a usable sklearn estimator."
        )

    missing = [
        name
        for name in PPG_FEATURES
        if name not in features
    ]

    if missing:

        raise ValueError(
            "Missing PPG features: "
            + ", ".join(missing)
        )

    row = pd.DataFrame(
        [[
            features[name]
            for name in PPG_FEATURES
        ]],
        columns=PPG_FEATURES
    )

    prediction = int(
        estimator.predict(row)[0]
    )

    if hasattr(
        estimator,
        "predict_proba"
    ):

        probability = float(
            estimator.predict_proba(
                row
            )[0, 1]
        )

    else:

        # Fallback for models without predict_proba
        probability = float(
            prediction
        )

    # --------------------------------------------------------
    # Risk category
    #
    # These are app display categories only.
    # They are NOT medical diagnostic thresholds.
    # --------------------------------------------------------

    if probability < 0.30:

        level = "LOW"

    elif probability < 0.60:

        level = "MODERATE"

    else:

        level = "HIGH"

    return (
        prediction,
        probability,
        level
    )


# ============================================================
# PPG RESULT UI
# ============================================================

def display_ppg_result(
    features
):

    try:

        pred, probability, level = (
            predict_ppg_cardiovascular(
                features
            )
        )

    except Exception as e:

        st.error(
            f"PPG cardiovascular prediction failed: {e}"
        )

        st.info(
            "Make sure models/ppg_cardiovascular_model.pkl "
            "is the latest 16-feature model."
        )

        return

    st.markdown(
        '<div class="ppg-result">',
        unsafe_allow_html=True
    )

    st.markdown(
        "### 🩸 PPG BLOOD PRESSURE RISK"
    )

    st.markdown(
        f'<div class="big">'
        f'{probability * 100:.1f}%'
        f'</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f"### {level} ESTIMATED RISK"
    )

    if pred == 1:

        st.warning(
            "The PPG model classified this signal "
            "as higher-risk for elevated blood pressure / "
            "hypertension."
        )

    else:

        st.success(
            "The PPG model classified this signal "
            "as lower-risk for elevated blood pressure / "
            "hypertension."
        )

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "#### PPG measurements"
    )

    a, b, c, d = st.columns(4)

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

    with d:

        st.metric(
            "Pulse peaks",
            f"{features['num_peaks']}"
        )

    st.info(
        "This camera PPG model estimates hypertension / "
        "elevated-blood-pressure risk from the captured pulse "
        "signal. It does not diagnose heart disease."
    )

    return (
        pred,
        probability,
        level
    )


# ============================================================
# CLINICAL HEART DISEASE PREDICTION
# ============================================================

def predict_clinical(values):

    if clinical_model is None:

        raise FileNotFoundError(
            "models/clinical_ensemble.pkl was not found."
        )

    row = pd.DataFrame(
        [[
            values[c]
            for c in CLINICAL_FEATURES
        ]],
        columns=CLINICAL_FEATURES
    )

    pred = int(
        clinical_model.predict(row)[0]
    )

    if hasattr(
        clinical_model,
        "predict_proba"
    ):

        probability = float(
            clinical_model.predict_proba(
                row
            )[0, 1]
        )

    else:

        probability = float(
            pred
        )

    if probability < 0.30:

        level = "LOW"

    elif probability < 0.60:

        level = "MODERATE"

    else:

        level = "HIGH"

    return (
        pred,
        probability,
        level
    )


# ============================================================
# CLINICAL INPUT SECTION
# ============================================================

def clinical_prediction_section(
    key_prefix,
    ppg_features=None
):

    st.markdown("---")

    st.markdown(
        "## ❤️ Predict Heart Disease Risk"
    )

    st.info(
        "Enter the clinical values below. "
        "Your trained clinical ensemble will calculate "
        "the estimated heart-disease risk."
    )

    p1, p2, p3 = st.columns(3)

    with p1:

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=50,
            key=f"{key_prefix}_age"
        )

        sex = st.selectbox(
            "Sex",
            [0, 1],
            format_func=lambda x:
                "Female (0)"
                if x == 0
                else "Male (1)",
            key=f"{key_prefix}_sex"
        )

        cp = st.selectbox(
            "Chest pain type (cp)",
            [0, 1, 2, 3],
            key=f"{key_prefix}_cp"
        )

        trestbps = st.number_input(
            "Resting blood pressure",
            min_value=50,
            max_value=250,
            value=120,
            key=f"{key_prefix}_trestbps"
        )

        chol = st.number_input(
            "Cholesterol",
            min_value=50,
            max_value=700,
            value=200,
            key=f"{key_prefix}_chol"
        )

    with p2:

        fbs = st.selectbox(
            "Fasting blood sugar",
            [0, 1],
            key=f"{key_prefix}_fbs"
        )

        restecg = st.selectbox(
            "Resting ECG",
            [0, 1, 2],
            key=f"{key_prefix}_restecg"
        )

        # Use PPG HR as the initial value
        default_thalach = 150

        if ppg_features is not None:

            ppg_hr = int(
                round(
                    ppg_features[
                        "heart_rate"
                    ]
                )
            )

            default_thalach = int(
                np.clip(
                    ppg_hr,
                    50,
                    250
                )
            )

        thalach = st.number_input(
            "Maximum heart rate",
            min_value=50,
            max_value=250,
            value=default_thalach,
            key=f"{key_prefix}_thalach"
        )

        exang = st.selectbox(
            "Exercise-induced angina",
            [0, 1],
            key=f"{key_prefix}_exang"
        )

        oldpeak = st.number_input(
            "ST depression (oldpeak)",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1,
            key=f"{key_prefix}_oldpeak"
        )

    with p3:

        slope = st.selectbox(
            "Slope",
            [0, 1, 2],
            key=f"{key_prefix}_slope"
        )

        ca = st.selectbox(
            "Major vessels (ca)",
            [0, 1, 2, 3],
            key=f"{key_prefix}_ca"
        )

        thal = st.selectbox(
            "Thal",
            [0, 1, 2, 3],
            key=f"{key_prefix}_thal"
        )

    if st.button(
        "❤️ Predict Heart Disease Risk",
        type="primary",
        use_container_width=True,
        key=f"{key_prefix}_predict"
    ):

        values = {

            "age":
                age,

            "sex":
                sex,

            "cp":
                cp,

            "trestbps":
                trestbps,

            "chol":
                chol,

            "fbs":
                fbs,

            "restecg":
                restecg,

            "thalach":
                thalach,

            "exang":
                exang,

            "oldpeak":
                oldpeak,

            "slope":
                slope,

            "ca":
                ca,

            "thal":
                thal,
        }

        try:

            pred, probability, level = (
                predict_clinical(
                    values
                )
            )

            st.markdown("---")

            st.markdown(
                '<div class="result">',
                unsafe_allow_html=True
            )

            st.markdown(
                "### ❤️ ESTIMATED HEART DISEASE RISK"
            )

            st.markdown(
                f'<div class="big">'
                f'{probability * 100:.1f}%'
                f'</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f"### {level} RISK"
            )

            if pred == 1:

                st.warning(
                    "The clinical model classified "
                    "this input as higher-risk."
                )

            else:

                st.success(
                    "The clinical model classified "
                    "this input as lower-risk."
                )

            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )

            st.success(
                f"Prediction complete — "
                f"{probability * 100:.1f}% "
                f"estimated heart-disease risk."
            )

            if ppg_features is not None:

                st.markdown(
                    "### 🩸 PPG measurements used "
                    "during the scan"
                )

                a, b, c = st.columns(3)

                with a:

                    st.metric(
                        "Heart rate",
                        f"{ppg_features['heart_rate']:.1f} BPM"
                    )

                with b:

                    st.metric(
                        "SDNN",
                        f"{ppg_features['sdnn']:.3f} s"
                    )

                with c:

                    st.metric(
                        "RMSSD",
                        f"{ppg_features['rmssd']:.3f} s"
                    )

            st.info(
                "This is an AI model estimate based on "
                "the entered clinical values. It is not "
                "a medical diagnosis."
            )

        except Exception as e:

            st.error(
                f"Prediction failed: {e}"
            )


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">'
    '❤️ Heart Disease Risk Prediction'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'AI-assisted screening using fingertip PPG '
    'or clinical medical information'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# PAGE STATE
# ============================================================

if "page" not in st.session_state:

    st.session_state.page = "home"


# ============================================================
# HOME
# ============================================================

if st.session_state.page == "home":

    st.markdown(
        "### Choose how you want to check your risk"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            <div class="card">

            <h2>🩸 Fingertip Scan</h2>

            <p>
            Use your camera to capture a pulse/PPG signal.
            </p>

            <p class="small">
            Works with desktop webcam and mobile browser camera.
            </p>

            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button(
            "🩸 Start Fingertip Scan",
            use_container_width=True
        ):

            st.session_state.page = (
                "fingertip"
            )

            st.rerun()

    with col2:

        st.markdown(
            """
            <div class="card">

            <h2>📄 Medical Report</h2>

            <p>
            Upload a medical report and enter the required
            clinical values.
            </p>

            <p class="small">
            The clinical ensemble produces the
            heart-disease risk estimate.
            </p>

            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button(
            "📄 Use Medical Report",
            use_container_width=True
        ):

            st.session_state.page = (
                "report"
            )

            st.rerun()

    st.info(
        "For the fingertip option, place one fingertip "
        "directly over the rear camera and keep it still "
        "during recording."
    )


# ============================================================
# FINGERTIP PAGE
# ============================================================

elif st.session_state.page == "fingertip":

    if st.button("← Back"):

        if (
            "mobile_collector"
            in st.session_state
        ):

            st.session_state.mobile_collector.stop()

        st.session_state.page = (
            "home"
        )

        st.rerun()

    st.title(
        "🩸 Fingertip PPG Scan"
    )

    st.markdown(
        """
        **For mobile:** allow camera permission, then place
        your fingertip completely over the rear camera lens.
        Keep gentle, steady pressure and do not move.

        **For desktop:** allow webcam permission and place
        your fingertip in front of the webcam.
        """
    )

    mode = st.radio(
        "Choose camera",
        [
            "📱 Mobile browser camera",
            "🖥️ Desktop webcam"
        ],
        horizontal=True
    )


    # ========================================================
    # MOBILE
    # ========================================================

    if mode == "📱 Mobile browser camera":

        if not WEBRTC_OK:

            st.error(
                "streamlit-webrtc is not installed. "
                "Add streamlit-webrtc and av to requirements.txt."
            )

        else:

            st.markdown(
                "### Step 1 — Start the camera"
            )

            st.warning(
                "After starting the camera, keep your fingertip "
                "over the camera for about 20–30 seconds."
            )

            if (
                "mobile_collector"
                not in st.session_state
            ):

                st.session_state.mobile_collector = (
                    MobilePPGCollector()
                )

            mobile_collector = (
                st.session_state.mobile_collector
            )

            if st.button(
                "🔄 Clear previous mobile samples"
            ):

                mobile_collector.reset()

                st.rerun()

            mobile_video_callback = (
                make_mobile_video_callback(
                    mobile_collector
                )
            )

            webrtc_ctx = webrtc_streamer(

                key="cardioppg_mobile_camera_v3",

                mode=WebRtcMode.SENDRECV,

                video_frame_callback=
                    mobile_video_callback,

                rtc_configuration={
                    "iceServers": [
                        {
                            "urls": [
                                "stun:stun.l.google.com:19302"
                            ]
                        }
                    ]
                },

                media_stream_constraints={
                    "video": {
                        "facingMode": {
                            "ideal":
                                "environment"
                        },

                        "width": {
                            "ideal":
                                640
                        },

                        "height": {
                            "ideal":
                                480
                        },
                    },

                    "audio": False,
                },

                async_processing=True,
            )

            count = (
                mobile_collector.count()
            )

            duration = (
                mobile_collector.duration()
            )

            if (
                webrtc_ctx.state.playing
                and count == 0
            ):

                st.info(
                    "Camera connection is active, but "
                    "no frames have reached the server yet. "
                    "Keep the preview running for a few seconds."
                )

            st.markdown(
                "### Camera status"
            )

            c1, c2, c3 = st.columns(3)

            with c1:

                st.metric(
                    "Samples received",
                    count
                )

            with c2:

                st.metric(
                    "Recorded time",
                    f"{duration:.1f} s"
                )

            with c3:

                if count > 0:

                    fps = (
                        count /
                        max(
                            duration,
                            0.001
                        )
                    )

                    st.metric(
                        "Approx FPS",
                        f"{fps:.1f}"
                    )

                else:

                    st.metric(
                        "Approx FPS",
                        "0"
                    )

            if count == 0:

                st.error(
                    "No frames have reached the PPG collector yet. "
                    "Make sure camera permission is allowed "
                    "and the camera preview is running."
                )

            elif count < 100:

                st.info(
                    "Camera connected. Continue recording..."
                )

            else:

                st.success(
                    "Camera samples are being received."
                )

            st.markdown(
                "### Step 2 — Analyze"
            )

            if st.button(
                "🔬 Analyze Mobile PPG",
                type="primary",
                use_container_width=True,
            ):

                timestamps, samples = (
                    mobile_collector.get_data()
                )

                features, error = (
                    calculate_ppg_features(
                        timestamps,
                        samples
                    )
                )

                if error:

                    st.error(
                        error
                    )

                else:

                    st.success(
                        "PPG analysis completed."
                    )

                    display_ppg_result(
                        features
                    )

                    st.markdown("---")

                    st.markdown(
                        "### Optional clinical "
                        "heart-disease prediction"
                    )

                    st.info(
                        "If you want an actual heart-disease "
                        "prediction, enter the clinical values "
                        "below. The PPG scan alone does not "
                        "provide the 13 clinical variables "
                        "required by the heart-disease model."
                    )

                    clinical_prediction_section(
                        key_prefix="mobile",
                        ppg_features=features
                    )


    # ========================================================
    # DESKTOP WEBCAM
    # ========================================================

    else:

        st.markdown(
            "### Desktop webcam"
        )

        st.info(
            "Click Start. Put your fingertip over the webcam "
            "and keep it still for approximately 20–30 seconds."
        )

        if (
            "desktop_running"
            not in st.session_state
        ):

            st.session_state.desktop_running = (
                False
            )

        if not st.session_state.desktop_running:

            if st.button(
                "▶ Start Desktop Camera",
                type="primary",
                use_container_width=True
            ):

                st.session_state.desktop_running = (
                    True
                )

                st.rerun()

        else:

            if st.button(
                "⏹ Stop Desktop Camera",
                use_container_width=True
            ):

                st.session_state.desktop_running = (
                    False
                )

                st.rerun()

            camera_placeholder = (
                st.empty()
            )

            status_placeholder = (
                st.empty()
            )

            cap = cv2.VideoCapture(
                0
            )

            if not cap.isOpened():

                st.error(
                    "Could not open the desktop webcam. "
                    "Close other applications using the camera "
                    "and try again."
                )

            else:

                samples = []
                timestamps = []

                start = time.monotonic()

                while (
                    st.session_state.desktop_running
                ):

                    ok, frame = (
                        cap.read()
                    )

                    if not ok:

                        break

                    h, w = (
                        frame.shape[:2]
                    )

                    y1 = int(
                        h * 0.20
                    )

                    y2 = int(
                        h * 0.80
                    )

                    x1 = int(
                        w * 0.20
                    )

                    x2 = int(
                        w * 0.80
                    )

                    roi = frame[
                        y1:y2,
                        x1:x2
                    ]

                    if roi.size > 0:

                        red = (
                            roi[:, :, 2]
                            .astype(float)
                        )

                        value = float(
                            np.median(red)
                        )

                        samples.append(
                            value
                        )

                        timestamps.append(
                            time.monotonic()
                        )

                    display = (
                        frame.copy()
                    )

                    cv2.rectangle(
                        display,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    elapsed = (
                        time.monotonic()
                        - start
                    )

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
                        cv2.cvtColor(
                            display,
                            cv2.COLOR_BGR2RGB
                        ),
                        channels="RGB",
                        use_container_width=True
                    )

                    status_placeholder.write(
                        f"Samples collected: "
                        f"{len(samples)} | "
                        f"Time: {elapsed:.1f}s"
                    )

                    if elapsed >= 25:

                        break

                    time.sleep(
                        0.02
                    )

                cap.release()

                if len(samples) < 100:

                    st.error(
                        f"Only {len(samples)} camera samples "
                        f"were collected. Try again and keep "
                        f"your fingertip over the webcam."
                    )

                else:

                    features, error = (
                        calculate_ppg_features(
                            np.asarray(
                                timestamps
                            ),
                            np.asarray(
                                samples
                            )
                        )
                    )

                    if error:

                        st.error(
                            error
                        )

                    else:

                        st.success(
                            "Desktop PPG analysis completed."
                        )

                        display_ppg_result(
                            features
                        )

                        st.markdown("---")

                        st.markdown(
                            "### Optional clinical "
                            "heart-disease prediction"
                        )

                        st.info(
                            "If you want an actual heart-disease "
                            "prediction, enter the clinical values "
                            "below."
                        )

                        clinical_prediction_section(
                            key_prefix="desktop",
                            ppg_features=features
                        )

                st.session_state.desktop_running = (
                    False
                )


# ============================================================
# MEDICAL REPORT PAGE
# ============================================================

elif st.session_state.page == "report":

    if st.button("← Back"):

        st.session_state.page = (
            "home"
        )

        st.rerun()

    st.title(
        "📄 Medical Report"
    )

    st.write(
        "Upload the report image for reference, then enter "
        "the required clinical values."
    )

    uploaded = st.file_uploader(
        "Upload medical report",
        type=[
            "png",
            "jpg",
            "jpeg",
            "webp"
        ]
    )

    if uploaded is not None:

        st.image(
            uploaded,
            caption="Uploaded medical report",
            use_container_width=True
        )

    st.markdown(
        "### Clinical values"
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=50
        )

        sex = st.selectbox(
            "Sex",
            [0, 1],
            format_func=lambda x:
                "Female (0)"
                if x == 0
                else "Male (1)"
        )

        cp = st.selectbox(
            "Chest pain type (cp)",
            [0, 1, 2, 3]
        )

        trestbps = st.number_input(
            "Resting blood pressure",
            min_value=50,
            max_value=250,
            value=120
        )

        chol = st.number_input(
            "Cholesterol",
            min_value=50,
            max_value=700,
            value=200
        )

    with c2:

        fbs = st.selectbox(
            "Fasting blood sugar",
            [0, 1]
        )

        restecg = st.selectbox(
            "Resting ECG",
            [0, 1, 2]
        )

        thalach = st.number_input(
            "Maximum heart rate",
            min_value=50,
            max_value=250,
            value=150
        )

        exang = st.selectbox(
            "Exercise-induced angina",
            [0, 1]
        )

        oldpeak = st.number_input(
            "ST depression (oldpeak)",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1
        )

    with c3:

        slope = st.selectbox(
            "Slope",
            [0, 1, 2]
        )

        ca = st.selectbox(
            "Major vessels (ca)",
            [0, 1, 2, 3]
        )

        thal = st.selectbox(
            "Thal",
            [0, 1, 2, 3]
        )

    if st.button(
        "❤️ Predict Heart Disease Risk",
        type="primary",
        use_container_width=True
    ):

        values = {

            "age":
                age,

            "sex":
                sex,

            "cp":
                cp,

            "trestbps":
                trestbps,

            "chol":
                chol,

            "fbs":
                fbs,

            "restecg":
                restecg,

            "thalach":
                thalach,

            "exang":
                exang,

            "oldpeak":
                oldpeak,

            "slope":
                slope,

            "ca":
                ca,

            "thal":
                thal,
        }

        try:

            pred, probability, level = (
                predict_clinical(
                    values
                )
            )

            st.markdown("---")

            st.markdown(
                '<div class="result">',
                unsafe_allow_html=True
            )

            st.markdown(
                "### ❤️ ESTIMATED HEART DISEASE RISK"
            )

            st.markdown(
                f'<div class="big">'
                f'{probability * 100:.1f}%'
                f'</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f"### {level} RISK"
            )

            if pred == 1:

                st.warning(
                    "The clinical model classified "
                    "this input as higher-risk."
                )

            else:

                st.success(
                    "The clinical model classified "
                    "this input as lower-risk."
                )

            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )

            st.info(
                "This is an AI model estimate based on "
                "the entered clinical values, not a medical diagnosis."
            )

        except Exception as e:

            st.error(
                f"Prediction failed: {e}"
            )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "Heart Disease Risk Prediction • "
    "Supervised PPG cardiovascular-risk model + "
    "clinical heart-disease ensemble"
)