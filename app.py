import streamlit as st
import joblib
import pandas as pd
import numpy as np
import subprocess
import sys
import os
from pathlib import Path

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

.risk-low {
    font-size: 27px;
    font-weight: 800;
}

.risk-moderate {
    font-size: 27px;
    font-weight: 800;
}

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

.section-title {
    color: #0f172a;
    margin-top: 20px;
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

</style>
""",
    unsafe_allow_html=True
)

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

# =========================================================
# HOME OPTIONS
# =========================================================

st.markdown("## Choose your screening method")

col1, col2 = st.columns(2)

with col1:

    st.markdown(
        """
<div class="card">

<h2>🩸 Fingertip Scan</h2>

<p>
Place your fingertip over the camera and capture a PPG signal.
The application checks the signal, calculates pulse and HRV
features, and produces the PPG screening result.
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
Upload the clinical report first. Then enter the values that are
actually available in the report. The application will use the
trained clinical ensemble to calculate the heart-disease risk.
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

            st.success("Medical report uploaded successfully.")

            st.markdown(
                """
**Important:** The model does not invent missing clinical values.
Enter the values from the report.
"""
            )

    st.markdown("---")

    st.markdown("### Clinical parameters")

    st.caption(
        "Enter the clinical values available in the report."
    )

    input_values = {}

    c1, c2, c3 = st.columns(3)

    # -----------------------------------------------------
    # COLUMN 1
    # -----------------------------------------------------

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

    # -----------------------------------------------------
    # COLUMN 2
    # -----------------------------------------------------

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

    # -----------------------------------------------------
    # COLUMN 3
    # -----------------------------------------------------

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

    # =====================================================
    # PREDICTION BUTTON
    # =====================================================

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

            # ---------------------------------------------
            # MODEL PREDICTION
            # ---------------------------------------------

            prediction = int(
                clinical_model.predict(df)[0]
            )

            probability = float(
                clinical_model.predict_proba(df)[0][1]
            )

            percentage = probability * 100

            # ---------------------------------------------
            # RISK LEVEL
            # ---------------------------------------------

            if percentage < 30:

                level = "LOW"
                level_class = "risk-low"

            elif percentage < 60:

                level = "MODERATE"
                level_class = "risk-moderate"

            else:

                level = "HIGH"
                level_class = "risk-high"

            # ---------------------------------------------
            # FINAL RESULT
            # ---------------------------------------------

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
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <div class="{level_class}">
                {level} RISK
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                "<br>",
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
                <p class="small">
                This is an experimental AI screening result and
                is not a medical diagnosis.
                </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            # ---------------------------------------------
            # DETAILS
            # ---------------------------------------------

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

<strong>Instructions</strong>

<br><br>

1. Place one fingertip over the camera.
2. Cover the camera/flash area properly.
3. Keep your finger steady.
4. The application will capture the PPG signal.
5. Signal quality and pulse characteristics will be calculated.

</div>
""",
        unsafe_allow_html=True
    )

    st.markdown("### Start camera scan")

    if st.button(
        "📷 Start 30-Second Fingertip Scan",
        use_container_width=True,
        type="primary"
    ):

        # -------------------------------------------------
        # CAMERA
        # -------------------------------------------------

        if not CAMERA_SCRIPT.exists():

            st.error(
                f"Camera script not found:\n{CAMERA_SCRIPT}"
            )

        else:

            with st.spinner(
                "Starting camera and capturing PPG..."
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
                    "Camera capture failed."
                )

                if camera_result.stderr:

                    st.code(
                        camera_result.stderr
                    )

            else:

                st.success(
                    "PPG recording completed."
                )

                # -----------------------------------------
                # PROCESS PPG
                # -----------------------------------------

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

                            st.code(
                                process_result.stderr
                            )

                    else:

                        st.success(
                            "PPG processing completed."
                        )

                # -----------------------------------------
                # QUALITY
                # -----------------------------------------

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

                # -----------------------------------------
                # READ FEATURES
                # -----------------------------------------

                if PPG_FEATURE_FILE.exists():

                    try:

                        ppg_df = pd.read_csv(
                            PPG_FEATURE_FILE
                        )

                        if len(ppg_df) > 0:

                            row = ppg_df.iloc[-1]

                            st.markdown("---")

                            st.markdown(
                                "### ❤️ PPG Results"
                            )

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

                            # ---------------------------------
                            # PPG MODEL
                            # ---------------------------------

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

                                missing = [
                                    x
                                    for x in ppg_features
                                    if x not in row.index
                                ]

                                if not missing:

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

                            st.markdown(
                                """
                                <div class="warning-box">

                                <strong>Important</strong><br><br>

                                The fingertip scan currently provides
                                PPG-based pulse and waveform screening.
                                It should not be interpreted as a
                                clinical diagnosis of heart disease.

                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                        else:

                            st.error(
                                "No PPG feature row was found."
                            )

                    except Exception as e:

                        st.error(
                            f"Could not read PPG features: {e}"
                        )

                else:

                    st.error(
                        "PPG feature file was not generated."
                    )

# =========================================================
# BACK BUTTON
# =========================================================

if st.session_state.screening_method is not None:

    st.markdown("---")

    if st.button("⬅ Back to Home"):

        st.session_state.screening_method = None
        st.rerun()

# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "CardioPPG • AI-assisted cardiovascular screening prototype"
)