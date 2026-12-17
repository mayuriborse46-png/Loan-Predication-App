
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide"
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "Logistic_model.pkl"

# CUSTOM CSS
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
</style>
""", unsafe_allow_html=True)

# LOAD MODEL
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Logistic_model.pkl not found. Run main.py first."
        )
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Model Loading Error: {e}")
    st.stop()

# SIDEBAR
with st.sidebar:
    st.title("🏦 LoanPredict")
    st.divider()
    st.subheader("Dashboard")
    st.write("📊 Loan Prediction")
    st.write("👤 Applicant Details")
    st.write("🤖 Logistic Regression")
    st.divider()
    st.subheader("About Project")
    st.write(
        "Machine Learning application "
        "to predict loan approval status."
    )

# HEADER
st.markdown(
    '<div class="main-title">🏦 Loan Approval Prediction</div>',
    unsafe_allow_html=True
)

st.write("Smart Banking | AI Powered Loan Eligibility System")
st.divider()

# DASHBOARD
col1, col2, col3 = st.columns(3)

col1.metric("ML Algorithm", "Logistic Regression")
col2.metric("Prediction Type", "Classification")
col3.metric("Output", "Approved / Rejected")

# APPLICANT FORM
st.header("👤 Applicant Information")

with st.form("loan_form"):

    st.subheader("Personal Information")

    c1, c2, c3 = st.columns(3)

    with c1:
        gender = st.selectbox(
            "Gender", ["Male", "Female"]
        )

        married = st.selectbox(
            "Married", ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents", ["0", "1", "2", "3+"]
        )

    with c2:
        education = st.selectbox(
            "Education", ["Graduate", "Not Graduate"]
        )

        self_employed = st.selectbox(
            "Self Employed", ["No", "Yes"]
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
    st.subheader("💰 Financial Information")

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

    submitted = st.form_submit_button(
        "🔍 Predict Loan Approval",
        use_container_width=True
    )

# PREDICTION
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
        prediction = model.predict(input_data)[0]

        probabilities = model.predict_proba(input_data)[0]
        classes = list(model.classes_)

        approval_index = classes.index("Y")
        approval_probability = probabilities[approval_index]

        st.divider()
        st.header("📊 Prediction Result")

        if prediction == "Y":

            st.success("🎉 LOAN APPROVED")

            st.markdown(
                "Your loan application is predicted as approved."
            )

        else:

            st.error("❌ LOAN REJECTED")

            st.markdown(
                "Your loan application is predicted as rejected."
            )

        st.subheader("📈 Approval Probability")

        st.progress(float(approval_probability))

        st.metric(
            "Loan Approval Chance",
            f"{approval_probability * 100:.2f}%"
        )

        with st.expander("View Applicant Details"):
            st.dataframe(
                input_data,
                use_container_width=True
            )

    except Exception as e:
        st.error(f"Prediction Error: {e}")

# FOOTER
st.divider()

st.markdown(
    "<center>🏦 Loan Approval Prediction System | "
    "Powered by Machine Learning</center>",
    unsafe_allow_html=True
)
