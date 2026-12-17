
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import LabelEncoder

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Loan Approval Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- FILE PATHS ----------------
BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "Logistic_model.pkl"
DATA_PATH = BASE_DIR / "loan.csv"

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background-color: #F3F6FC;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102A43, #243B55);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #102A43;
}

.subtitle {
    color: #64748B;
    font-size: 16px;
}

.metric-card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    box-shadow: 0px 3px 15px rgba(0,0,0,0.06);
    border-left: 5px solid #2563EB;
    margin-bottom: 15px;
}

.result-card {
    background: white;
    padding: 30px;
    border-radius: 18px;
    text-align: center;
    box-shadow: 0px 3px 18px rgba(0,0,0,0.08);
}

.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(90deg, #2563EB, #1D4ED8);
    color: white;
    border-radius: 10px;
    height: 48px;
    font-weight: bold;
    border: none;
}

div[data-testid="stFormSubmitButton"] button {
    width: 100%;
}

h2, h3 {
    color: #102A43;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown(
    '<div class="main-title">🏦 Loan Approval Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Smart Banking | AI Powered Loan Eligibility System</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- SIDEBAR ----------------
with st.sidebar:

    st.markdown("# 🏦 LoanPredict")
    st.markdown("---")

    st.markdown("### Dashboard")
    st.write("📊 Loan Prediction")
    st.write("👤 Applicant Details")
    st.write("🤖 ML Model: Logistic Regression")

    st.markdown("---")

    st.markdown("### About Project")
    st.write(
        "This application uses Machine Learning "
        "to predict loan approval status."
    )

    st.markdown("---")
    st.caption("Developed using Python & Streamlit")


# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}"
        )

    return joblib.load(MODEL_PATH)


# ---------------- LOAD ENCODERS ----------------
@st.cache_resource
def load_encoders():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH.name}"
        )

    df = pd.read_csv(DATA_PATH)

    # Remove Loan_ID
    df.drop(
        columns=["Loan_ID"],
        errors="ignore",
        inplace=True
    )

    # Handle missing values
    for col in df.columns:

        if pd.api.types.is_numeric_dtype(df[col]):

            mean_value = df[col].mean()

            if pd.notna(mean_value):
                df[col] = df[col].fillna(mean_value)

        else:

            mode_values = df[col].mode()

            if not mode_values.empty:
                df[col] = df[col].fillna(mode_values[0])
            else:
                df[col] = df[col].fillna("Unknown")

    # Fit Label Encoders
    encoders = {}

    for col in df.columns:

        if df[col].dtype == "object":

            le = LabelEncoder()

            le.fit(df[col].astype(str))

            encoders[col] = le

    return encoders


# ---------------- INITIALIZE MODEL ----------------
try:

    model = load_model()

    encoders = load_encoders()

    if "Loan_Status" not in encoders:
        raise ValueError(
            "Loan_Status encoder not found in dataset."
        )

except Exception as e:

    st.error(f"Model Loading Error: {e}")

    st.stop()


# ---------------- DASHBOARD METRICS ----------------
col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("""
    <div class="metric-card">
        <h4>🤖 ML Algorithm</h4>
        <h2>Logistic Regression</h2>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown("""
    <div class="metric-card">
        <h4>📋 Prediction Type</h4>
        <h2>Binary Classification</h2>
    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown("""
    <div class="metric-card">
        <h4>🎯 Output</h4>
        <h2>Approved / Rejected</h2>
    </div>
    """, unsafe_allow_html=True)


# ---------------- INPUT FORM ----------------
st.markdown("## 👤 Applicant Information")

st.write(
    "Fill in the applicant details to check loan eligibility."
)

with st.form("loan_form"):

    st.markdown("### Personal Information")

    c1, c2, c3 = st.columns(3)

    with c1:

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        married = st.selectbox(
            "Married",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["0", "1", "2", "3+"]
        )

    with c2:

        education = st.selectbox(
            "Education",
            ["Graduate", "Not Graduate"]
        )

        self_employed = st.selectbox(
            "Self Employed",
            ["No", "Yes"]
        )

        property_area = st.selectbox(
            "Property Area",
            ["Urban", "Semiurban", "Rural"]
        )

    with c3:

        credit_history = st.selectbox(
            "Credit History",
            [1.0, 0.0],
            format_func=lambda x:
            "Good (1)" if x == 1.0 else "Poor (0)"
        )

    st.divider()

    st.markdown("### 💰 Financial Information")

    c4, c5 = st.columns(2)

    with c4:

        applicant_income = st.number_input(
            "Applicant Income",
            min_value=0,
            value=5000,
            step=500
        )

        coapplicant_income = st.number_input(
            "Coapplicant Income",
            min_value=0.0,
            value=0.0,
            step=500.0
        )

    with c5:

        loan_amount = st.number_input(
            "Loan Amount (Thousands)",
            min_value=0.0,
            value=120.0,
            step=10.0
        )

        loan_amount_term = st.number_input(
            "Loan Term (Months)",
            min_value=1.0,
            value=360.0,
            step=12.0
        )

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Predict Loan Approval",
        use_container_width=True
    )


# ---------------- PREDICTION ----------------
if submitted:

    input_data = pd.DataFrame([{

        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_amount_term,
        "Credit_History": credit_history,
        "Property_Area": property_area

    }])

    try:

        # Encode categorical features
        for col, encoder in encoders.items():

            if col == "Loan_Status":
                continue

            if col not in input_data.columns:
                continue

            value = str(input_data[col].iloc[0])

            if value not in encoder.classes_:

                raise ValueError(
                    f"Unknown category '{value}' in {col}. "
                    "Check training dataset categories."
                )

            input_data[col] = encoder.transform(
                input_data[col].astype(str)
            )

        # Match model training feature order
        if hasattr(model, "feature_names_in_"):

            feature_columns = list(model.feature_names_in_)

        else:

            feature_columns = [
                "Gender",
                "Married",
                "Dependents",
                "Education",
                "Self_Employed",
                "ApplicantIncome",
                "CoapplicantIncome",
                "LoanAmount",
                "Loan_Amount_Term",
                "Credit_History",
                "Property_Area"
            ]

        input_data = input_data[feature_columns]

        # Make Prediction
        prediction = model.predict(input_data)[0]

        # Decode prediction
        target_encoder = encoders["Loan_Status"]

        if target_encoder.classes_.dtype.kind in "iu":

            result = target_encoder.inverse_transform(
                [int(prediction)]
            )[0]

        elif isinstance(prediction, str):

            result = prediction

        else:

            result = target_encoder.inverse_transform(
                [int(prediction)]
            )[0]

        # Display Result
        st.divider()

        st.markdown("## 📊 Prediction Result")

        if result == "Y":

            st.markdown("""
            <div class="result-card">
                <h1>🎉</h1>
                <h2 style="color:#16A34A;">
                    LOAN APPROVED
                </h2>
                <p>
                    Your loan application is predicted as approved.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-card">
                <h1>❌</h1>
                <h2 style="color:#DC2626;">
                    LOAN REJECTED
                </h2>
                <p>
                    Your loan application is predicted as rejected.
                </p>
            </div>
            """, unsafe_allow_html=True)

        # ---------------- PROBABILITY ----------------
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(
                input_data
            )[0]

            classes = list(model.classes_)

            if target_encoder.classes_.dtype.kind in "iu":

                approved_class = target_encoder.transform(
                    ["Y"]
                )[0]

            else:

                approved_class = "Y"

            if approved_class in classes:

                class_index = classes.index(approved_class)

                approval_probability = probabilities[class_index]

                st.markdown("### 📈 Approval Probability")

                st.progress(
                    float(approval_probability)
                )

                st.metric(
                    "Loan Approval Chance",
                    f"{approval_probability * 100:.2f}%"
                )

        # ---------------- APPLICANT DETAILS ----------------
        with st.expander("View Applicant Details"):

            st.dataframe(
                pd.DataFrame([{

                    "Gender": gender,
                    "Married": married,
                    "Dependents": dependents,
                    "Education": education,
                    "Applicant Income": applicant_income,
                    "Coapplicant Income": coapplicant_income,
                    "Loan Amount": loan_amount,
                    "Credit History": credit_history,
                    "Property Area": property_area

                }]),
                use_container_width=True
            )

    except Exception as e:

        st.error(f"Prediction Error: {e}")


# ---------------- FOOTER ----------------
st.divider()

st.markdown(
    "<center>🏦 Loan Approval Prediction System | "
    "Powered by Machine Learning</center>",
    unsafe_allow_html=True
)
