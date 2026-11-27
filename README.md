# ❤️ CardioPPG AI — Heart Disease Risk Prediction

An AI-assisted cardiovascular screening system that combines **clinical information** with **fingertip PPG (photoplethysmography) signals** to estimate heart-disease and blood-pressure-related risk through an interactive Streamlit application.

🚀 **Launch Live Application** | 📦 **View Source Code**

---

## 📌 Project Overview

Cardiovascular diseases are among the leading causes of serious health complications worldwide. Early screening can help identify individuals who may require further medical evaluation.

**CardioPPG AI** is an experimental AI-assisted screening application that combines:

- 🩺 Clinical cardiovascular information
- 🩸 Fingertip PPG signal analysis
- 🤖 Machine learning models
- 📊 Risk probability estimation
- 🌐 Interactive Streamlit interface

The system provides two complementary assessment workflows:

1. **Clinical Heart Disease Risk Prediction** using a supervised ensemble model trained on clinical cardiovascular features.
2. **Fingertip PPG Analysis** using camera-based PPG signal extraction and a supervised model trained from PPG-BP data to estimate blood-pressure/hypertension-related risk.

> **Important:** The PPG model estimates blood-pressure-related risk and does **not** directly diagnose heart disease. All predictions are experimental and should not be treated as a medical diagnosis.

---

## 🎯 Project Objectives

- Develop an AI-assisted cardiovascular screening application.
- Predict estimated heart disease risk from clinical information.
- Extract physiological information from fingertip camera PPG signals.
- Estimate blood-pressure-related risk from PPG-derived features.
- Provide an interactive web interface through Streamlit.
- Display prediction probabilities and risk categories.
- Combine clinical and physiological information into a single screening workflow.
- Communicate model limitations and uncertainty responsibly.

---

## ✨ Key Features

### 🩺 Clinical Heart Disease Risk Prediction

Enter clinical cardiovascular information such as:

- Age
- Sex
- Chest pain type
- Resting blood pressure
- Cholesterol
- Fasting blood sugar
- Resting ECG
- Maximum heart rate
- Exercise-induced angina
- ST depression
- ST slope
- Number of major vessels
- Thalassemia-related feature

The clinical machine-learning model then produces an estimated heart-disease risk score.

---

### 🩸 Fingertip PPG Analysis

The application supports camera-based PPG signal acquisition.

The user places a fingertip over the camera and records a short PPG signal.

The application performs:

1. Camera frame acquisition
2. Region-of-interest extraction
3. Red-channel signal extraction
4. Signal preprocessing
5. Band-pass filtering
6. Pulse peak detection
7. Heart-rate estimation
8. HRV-related feature extraction
9. PPG feature generation
10. Machine-learning inference

---

### 📱 Mobile Camera Support

The Streamlit application supports camera-based PPG acquisition through the browser.

The mobile workflow is designed for:

- Smartphone cameras
- Fingertip placement over the camera
- Real-time frame processing
- Automatic PPG sample collection
- Signal-quality checks
- PPG feature extraction

The application monitors:

- Number of collected samples
- Recording duration
- Estimated sampling rate

---

### 💻 Desktop Camera Support

A desktop/laptop camera workflow is also available using OpenCV.

The application extracts the fingertip-region signal and processes it using the same PPG feature extraction pipeline.

---

### 📊 Risk Visualization

The application displays:

- Estimated risk probability
- Risk level
- Heart rate
- HRV-related measurements
- Number of detected pulse peaks
- Signal quality information
- Model interpretation/disclaimers

Risk levels are categorized as:

| Probability | Risk Level |
|---|---|
| < 30% | 🟢 Low |
| 30–59% | 🟡 Moderate |
| ≥ 60% | 🔴 High |

These thresholds are application-level categories and should not be interpreted as clinical diagnostic thresholds.

---

## 🏗️ System Architecture

### Clinical Prediction Workflow

```text
             User Clinical Input
                     |
                     v
             Input Validation
                     |
                     v
          Clinical Feature Vector
                     |
                     v
          Ensemble ML Model
                     |
                     v
             Risk Probability
                     |
                     v
               Risk Level
                     |
                     v
          Streamlit Visualization
```

### PPG Prediction Workflow

```text
             Smartphone / Webcam
                     |
                     v
              Camera Frames
                     |
                     v
          Fingertip Region of Interest
                     |
                     v
             Red Channel PPG
                     |
                     v
          Signal Preprocessing
                     |
                     v
            Band-pass Filtering
                     |
                     v
             Peak Detection
                     |
                     v
          PPG Feature Extraction
                     |
                     v
          PPG Cardiovascular Model
                     |
                     v
      Blood Pressure Risk Estimate
                     |
                     v
          Streamlit Visualization
```

---

## 🔬 PPG Signal Processing

The camera-based PPG pipeline extracts physiological information from changes in light intensity caused by blood-volume variations in the fingertip.

The application performs:

### 1. Region-of-Interest Extraction

A central region of the camera frame is selected to reduce interference from the surrounding image.

### 2. Red-Channel Extraction

The red-channel intensity is used as the primary PPG signal because fingertip blood-volume changes produce measurable variations in transmitted/reflected red light.

### 3. Band-pass Filtering

The extracted signal is filtered to retain the primary physiological pulse-frequency range.

The current implementation uses approximately:

```text
0.7 Hz – 3.0 Hz
```

which corresponds approximately to:

```text
42 – 180 BPM
```

### 4. Pulse Peak Detection

Pulse peaks are detected from the filtered waveform.

The detected peaks are used to estimate:

- Heart rate
- RR intervals
- Heart-rate variability
- Pulse amplitude characteristics

### 5. Feature Extraction

The PPG model uses features including:

```text
heart_rate
sdnn
rmssd
std_ppg
min_ppg
max_ppg
ppg_range
pulse_amplitude
pulse_amplitude_std
rr_mean
rr_std
rr_cv
num_peaks
signal_energy
ppg_skew
ppg_kurtosis
```

---

## 🧠 Machine Learning Models

CardioPPG AI currently uses multiple models for different prediction tasks.

### ❤️ Clinical Model

**Model:** `clinical_ensemble.pkl`

The clinical model is a supervised machine-learning model trained using clinical cardiovascular features.

It predicts:

```text
Estimated Heart Disease Risk
```

The clinical model is the primary heart-disease classification component of the application.

---

### 🩸 PPG Model

**Model:** `ppg_cardiovascular_model.pkl`

The PPG model was trained using PPG-BP-derived data.

Its purpose is to estimate:

```text
Blood Pressure / Hypertension-Related Risk
```

It is **not** a direct heart-disease classifier.

---

### ⚠️ Legacy PPG Pattern Model

The repository may also contain:

```text
ppg_pattern_model.pkl
```

This earlier anomaly-detection model is not used as the current heart-disease classifier.

The current application uses the supervised PPG cardiovascular model for PPG-based risk estimation.

---

## 📊 Dataset

### Clinical Dataset

The clinical prediction component is based on a heart-disease dataset containing clinical cardiovascular variables.

The model uses 13 input features:

```text
age
sex
cp
trestbps
chol
fbs
restecg
thalach
exang
oldpeak
slope
ca
thal
```

The clinical dataset is used to train a supervised heart-disease classification model.

---

### PPG-BP Dataset

The PPG component uses the **PPG-BP dataset**.

The dataset contains:

- 219 subjects
- 657 PPG recordings
- Blood-pressure-related measurements
- PPG signals

The dataset provides blood-pressure/hypertension-related information rather than a direct binary heart-disease label.

Therefore, the PPG component is explicitly presented as a **blood-pressure-related risk estimator**, rather than a heart-disease diagnostic model.

---

## 📈 Model Performance

### Clinical Model

The clinical model achieved approximately:

```text
Accuracy: ~88.5%
```

during experimental evaluation.

Performance can vary depending on the train/test split, preprocessing, and dataset configuration.

---

### PPG Model

The supervised PPG model achieved approximately:

```text
Accuracy: ~60%
ROC-AUC: ~0.61
```

on its evaluation data.

These results indicate that the PPG component is experimental and should not be interpreted as a clinically validated diagnostic system.

---

## ⚠️ Model Interpretation

The application presents probability-like model outputs to help communicate estimated risk.

These values should **not** be interpreted as:

- Clinical diagnosis
- Confirmed disease probability
- Medical prognosis
- Replacement for laboratory testing
- Replacement for physician evaluation

The PPG component in particular is intended as an experimental research/screening feature.

---

## 💻 Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Web Framework | Streamlit |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Signal Processing | SciPy |
| Computer Vision | OpenCV |
| Model Serialization | Joblib |
| Camera Streaming | Streamlit WebRTC |
| PPG Processing | SciPy Signal Processing |
| Version Control | Git |
| Repository | GitHub |
| Deployment | Streamlit Community Cloud |

---

## 🖥️ Application Interface

The Streamlit application contains multiple workflows.

### 🏠 Home Dashboard

Provides:

- CardioPPG AI branding
- Project introduction
- Assessment options
- Clinical prediction workflow
- Fingertip PPG workflow

---

### 🩸 Fingertip PPG Assessment

The PPG interface provides:

- Mobile camera capture
- Desktop camera capture
- Recording status
- Sample count
- Recording duration
- Signal processing
- PPG feature extraction
- Blood-pressure-related risk estimation

---

### 🩺 Clinical Assessment

The clinical workflow allows users to enter cardiovascular information and obtain an estimated heart-disease risk score.

---

### 📄 Medical Report Workflow

The application also supports uploading medical-report images for use within the clinical assessment workflow.

Supported image formats include:

```text
PNG
JPG
JPEG
WEBP
```

---

## 📁 Project Structure

```text
CardioPPG/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   ├── clinical_ensemble.pkl
│   ├── fingertip_detector.pkl
│   ├── ppg_cardiovascular_model.pkl
│   └── ppg_pattern_model.pkl
│
├── data/
│   └── PPG_BP/
│       └── Data File/
│           └── PPG-BP dataset.xlsx
│
├── PulseDB/
│
├── camera_ppg.py
├── analyze_rgb_ppg.py
├── analyze_body_locations.py
├── predict_heart_disease.py
│
└── ...
```

The exact repository contents may evolve as additional experiments and analysis scripts are added.

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Sireesha-7809/HEART_DISEASE_PREDICTION.git
```

### 2. Navigate to the Project

```bash
cd HEART_DISEASE_PREDICTION
```

### 3. Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv venv
```

### 4. Activate the Environment

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 6. Run the Application

```powershell
streamlit run app.py
```

The application will be available at the local Streamlit address displayed in the terminal.

Usually:

```text
http://localhost:8501
```

---

## ☁️ Deployment

The project is configured for deployment using **Streamlit Community Cloud**.

The source repository is hosted on GitHub:

**GitHub Repository:**  
https://github.com/Sireesha-7809/HEART_DISEASE_PREDICTION

The application can be deployed by connecting the GitHub repository to Streamlit Community Cloud and selecting:

```text
Branch: main
Main file: app.py
```

---

## 🔄 Development Workflow

After modifying the application:

```powershell
python -m py_compile app.py
```

If there are no syntax errors:

```powershell
streamlit run app.py
```

Changes can then be committed and pushed:

```powershell
git add app.py
git commit -m "Update CardioPPG Streamlit application"
git push origin main
```

---

## 🧪 Experimental Validation

The project includes experimentation involving:

- Clinical heart-disease prediction
- PPG signal extraction
- RGB-channel analysis
- Camera-based PPG acquisition
- PPG feature engineering
- Blood-pressure-related classification
- Signal quality evaluation
- Multiple PPG datasets

These experiments are intended to evaluate the feasibility of combining computer vision, physiological signal processing, and machine learning for cardiovascular screening.

---

## ⚠️ Limitations and Responsible Use

CardioPPG AI is an **experimental AI-assisted screening system** and is not a medical diagnostic device.

Important limitations include:

- Camera-based PPG is sensitive to finger placement.
- Camera lighting can affect signal quality.
- Motion artifacts can distort the PPG waveform.
- Different cameras may produce different signal characteristics.
- Short recordings may not provide reliable physiological measurements.
- The PPG dataset is relatively small.
- The PPG dataset does not directly provide a heart-disease diagnosis label.
- The PPG model therefore estimates blood-pressure-related risk rather than heart-disease risk.
- Clinical prediction performance depends on the underlying dataset.
- False positives and false negatives are possible.
- Model probabilities are not necessarily calibrated clinical probabilities.
- The application has not been clinically validated.

### Responsible Use

The results should not be used to:

- Diagnose heart disease
- Start or stop medication
- Replace professional medical evaluation
- Make emergency medical decisions
- Determine definitive cardiovascular health

Users with health concerns should consult a qualified healthcare professional.

---

## 🔮 Future Improvements

Future development may include:

- Larger and more diverse PPG datasets
- Improved camera-based signal quality assessment
- Motion-artifact removal
- Adaptive filtering
- Advanced PPG morphology features
- Deep-learning-based PPG models
- Multi-modal clinical + PPG fusion
- External dataset validation
- Probability calibration
- Explainable AI
- Improved mobile optimization
- Real-time PPG waveform visualization
- Longer-term cardiovascular risk prediction
- Integration with wearable PPG devices
- Clinical validation with prospective datasets

---

## 🏆 Project Highlights

### ❤️ AI-Assisted Cardiovascular Screening

Combines machine learning with physiological signal processing.

### 📱 Camera-Based PPG

Uses a smartphone or webcam to capture fingertip PPG signals.

### 🧠 Machine Learning

Uses supervised models for clinical and PPG-based risk estimation.

### 🌐 Interactive Streamlit Application

Provides an accessible web interface for experimentation and demonstration.

### 🔬 Research-Oriented Architecture

Separates clinical heart-disease prediction from PPG blood-pressure-related risk estimation to avoid incorrectly presenting the PPG model as a heart-disease diagnostic model.

---

## 👩‍💻 Project Information

**Project Title:** Heart Disease Risk Prediction Using Clinical Data and Fingertip PPG

**Application Name:** CardioPPG AI

**Developer:** Sireesha

**Technology:** Python, Machine Learning, PPG Signal Processing, Computer Vision, Streamlit

**Repository:** `Sireesha-7809/HEART_DISEASE_PREDICTION`

---

## 📜 Disclaimer

CardioPPG AI is developed for **educational, research, and experimental screening purposes**.

The predictions generated by the system are not medical diagnoses and should not replace professional medical advice, clinical examination, laboratory testing, or validated cardiovascular assessment.

**AI-assisted screening ≠ medical diagnosis.**

---

## 🚀 Project Vision

CardioPPG AI explores how accessible camera technology, physiological signal processing, and machine learning can be combined to create low-cost cardiovascular screening tools.

The long-term goal is to investigate whether non-invasive PPG signals, combined with appropriate clinical information and validated machine-learning models, can support earlier identification of cardiovascular risk.

**Building technology for accessible AI-assisted cardiovascular screening.**
