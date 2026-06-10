import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="centered"
)

st.markdown("""
<style>
.main {
    padding-top: 1rem;
}

h1, h2, h3 {
    color: #0f172a;
}

.block-container {
    max-width: 900px;
}

.stButton button {
    background-color: #1f77b4;
    color: white;
    font-size: 18px;
    border-radius: 10px;
    height: 52px;
    font-weight: 700;
    border: none;
}

.stButton button:hover {
    background-color: #0d5cab;
    color: white;
}

.result-card {
    padding: 22px;
    border-radius: 14px;
    margin-top: 20px;
    text-align: center;
    font-size: 22px;
    font-weight: 700;
}

.approved {
    background-color: #dcfce7;
    color: #166534;
    border: 1px solid #86efac;
}

.rejected {
    background-color: #fee2e2;
    color: #991b1b;
    border: 1px solid #fecaca;
}
</style>
""", unsafe_allow_html=True)

# Load saved files
model = joblib.load("models/loan_model.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

st.title("🏦 Loan Approval Prediction System")

st.markdown("""
Use this Machine Learning application to predict whether a loan application is likely to be approved.

The model analyzes applicant profile, income details, credit history, and loan information.
""")

st.divider()

# ---------------- Personal Info ----------------
st.subheader("👤 Personal Information")

col1, col2 = st.columns(2)

with col1:
    person_age = st.number_input(
        "Age",
        min_value=18,
        max_value=80,
        value=30
    )

with col2:
    person_gender = st.selectbox(
        "Gender",
        ["male", "female"]
    )

col3, col4 = st.columns(2)

with col3:
    person_education = st.selectbox(
        "Education",
        [
            "High School",
            "Associate",
            "Bachelor",
            "Master",
            "Doctorate"
        ]
    )

with col4:
    person_emp_exp = st.number_input(
        "Employment Experience",
        min_value=0,
        max_value=50,
        value=5
    )

st.divider()

# ---------------- Financial Info ----------------
st.subheader("💰 Financial Information")

col5, col6 = st.columns(2)

with col5:
    person_income = st.number_input(
        "Annual Income",
        min_value=0,
        value=50000
    )

with col6:
    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=900,
        value=700
    )

col7, col8 = st.columns(2)

with col7:
    cb_person_cred_hist_length = st.number_input(
        "Credit History Length",
        min_value=0,
        max_value=50,
        value=5
    )

with col8:
    previous_loan_defaults_on_file = st.selectbox(
        "Previous Loan Default",
        ["No", "Yes"]
    )

st.divider()

# ---------------- Loan Info ----------------
st.subheader("🏦 Loan Information")

col9, col10 = st.columns(2)

with col9:
    loan_amnt = st.number_input(
        "Loan Amount",
        min_value=0,
        value=10000
    )

with col10:
    loan_int_rate = st.number_input(
        "Interest Rate (%)",
        min_value=0.0,
        max_value=40.0,
        value=10.5
    )

col11, col12 = st.columns(2)

with col11:
    loan_intent = st.selectbox(
        "Loan Purpose",
        [
            "PERSONAL",
            "EDUCATION",
            "MEDICAL",
            "VENTURE",
            "HOMEIMPROVEMENT",
            "DEBTCONSOLIDATION"
        ]
    )

with col12:
    person_home_ownership = st.selectbox(
        "Home Ownership",
        [
            "RENT",
            "OWN",
            "MORTGAGE",
            "OTHER"
        ]
    )

loan_percent_income = 0

if person_income > 0:
    loan_percent_income = loan_amnt / person_income

st.info(f"Calculated Loan-to-Income Ratio: {loan_percent_income:.2f}")

st.divider()

# ---------------- Prediction ----------------
predict = st.button(
    "🔍 Predict Loan Approval",
    use_container_width=True
)

if predict:
    input_data = pd.DataFrame({
        "person_age": [person_age],
        "person_gender": [person_gender],
        "person_education": [person_education],
        "person_income": [person_income],
        "person_emp_exp": [person_emp_exp],
        "person_home_ownership": [person_home_ownership],
        "loan_amnt": [loan_amnt],
        "loan_intent": [loan_intent],
        "loan_int_rate": [loan_int_rate],
        "loan_percent_income": [loan_percent_income],
        "cb_person_cred_hist_length": [cb_person_cred_hist_length],
        "credit_score": [credit_score],
        "previous_loan_defaults_on_file": [previous_loan_defaults_on_file]
    })

    input_data = pd.get_dummies(input_data)

    input_data = input_data.reindex(
        columns=feature_columns,
        fill_value=0
    )

    numeric_cols = [
        "person_age",
        "person_income",
        "person_emp_exp",
        "loan_amnt",
        "loan_int_rate",
        "loan_percent_income",
        "cb_person_cred_hist_length",
        "credit_score"
    ]

    input_data[numeric_cols] = scaler.transform(input_data[numeric_cols])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    col13, col14 = st.columns(2)

    with col13:
        st.metric(
            "Approval Probability",
            f"{probability:.2%}"
        )

    with col14:
        st.metric(
            "Rejection Probability",
            f"{(1 - probability):.2%}"
        )

    if prediction == 1:
        st.markdown(
            '<div class="result-card approved">✅ Loan Approved</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="result-card rejected">❌ Loan Rejected</div>',
            unsafe_allow_html=True
        )