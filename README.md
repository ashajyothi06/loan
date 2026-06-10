# 🏦 Loan Approval Prediction System

An end-to-end Machine Learning project that predicts whether a loan application is likely to be approved based on applicant information, financial history, and loan-related factors.

---

# 📌 Problem Statement

Banks and financial institutions process thousands of loan applications every year.

Manual loan evaluation can be:

* Time consuming
* Inconsistent
* Prone to human bias
* Difficult to scale

The objective of this project is to build a Machine Learning system that automatically predicts loan approval decisions using historical applicant data.

---

# 🎯 Business Objective

Develop an intelligent system that can:

* Analyze applicant details
* Predict loan approval status
* Reduce manual effort
* Improve decision-making speed
* Assist loan officers during screening

---

# 📊 Dataset Information

## Dataset Size

* 45,000 Loan Applications
* 14 Features

## Target Variable

| Value | Meaning       |
| ----- | ------------- |
| 1     | Loan Approved |
| 0     | Loan Rejected |

## Features

* person_age
* person_gender
* person_education
* person_income
* person_emp_exp
* person_home_ownership
* loan_amnt
* loan_intent
* loan_int_rate
* loan_percent_income
* cb_person_cred_hist_length
* credit_score
* previous_loan_defaults_on_file

---

# 🔍 Challenges Identified

## 1️⃣ Class Imbalance

Loan Status Distribution:

* Approved: 10,000
* Rejected: 35,000

This created an imbalanced classification problem where models could become biased toward predicting rejections.

---

## 2️⃣ Invalid Records

The dataset contained unrealistic values such as:

* Age = 144 years
* Employment Experience = 125 years

These records were removed during preprocessing.

---

## 3️⃣ Categorical Variables

Several columns contained categorical values:

* Gender
* Education
* Home Ownership
* Loan Intent
* Previous Loan Defaults

These were transformed using One-Hot Encoding.

---

# 🛠️ Solution Approach

## Data Cleaning

Performed:

* Duplicate checking
* Missing value verification
* Outlier identification
* Invalid record removal

## Exploratory Data Analysis (EDA)

Performed:

* Loan approval distribution analysis
* Correlation analysis
* Feature distribution analysis
* Outlier detection
* Feature relationship analysis

## Feature Engineering

Implemented:

* One-Hot Encoding
* Feature Scaling
* Stratified Train-Test Split

## Model Development

Built and evaluated:

* Logistic Regression
* Decision Tree Classifier
* Random Forest Classifier

## Evaluation Metrics

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC Score

---

# 🧰 Tech Stack

## Programming Language

* Python

## Data Processing

* Pandas
* NumPy

## Data Visualization

* Matplotlib
* Seaborn

## Machine Learning

* Scikit-Learn

## Model Serialization

* Joblib

## Frontend

* Streamlit

## Development Tools

* Jupyter Notebook
* VS Code
* Git
* GitHub

---

# 📂 Project Structure

```text
loan-approval-predictor/
│
├── data/
│   └── loan_data.csv
│
├── notebooks/
│   └── loan_eda_modeling.ipynb
│
├── models/
│   ├── loan_model.pkl
│   ├── scaler.pkl
│   └── feature_columns.pkl
│
├── app.py
├── requirements.txt
├── README.md
│
└── screenshots/
```

---

# ⚙️ Installation

## Clone Repository

```bash
git clone https://github.com/yourusername/loan-approval-predictor.git

cd loan-approval-predictor
```

## Create Virtual Environment

### Windows

```bash
python -m venv venv

venv\Scripts\activate
```

### Linux / Mac

```bash
python3 -m venv venv

source venv/bin/activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 📦 Requirements

```txt
streamlit==1.45.1
pandas==2.2.3
numpy==2.2.6
scikit-learn==1.6.1
joblib==1.5.1
matplotlib==3.10.3
seaborn==0.13.2
```

---

# 🚀 Running the Application

Start Streamlit:

```bash
streamlit run app.py
```

Application URL:

```text
http://localhost:8501
```

---

# 🧠 Machine Learning Pipeline

```text
Raw Dataset
     │
     ▼
Data Cleaning
     │
     ▼
Exploratory Data Analysis
     │
     ▼
Feature Engineering
     │
     ▼
Train-Test Split
     │
     ▼
Feature Scaling
     │
     ▼
Model Training
     │
     ▼
Model Evaluation
     │
     ▼
Model Serialization
     │
     ▼
Streamlit Deployment
```

---

# 📈 Model Performance

## Models Evaluated

* Logistic Regression
* Decision Tree
* Random Forest

## Metrics

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC

### Final Results

Update with your actual results:

```text
Random Forest

Accuracy : XX%
Precision: XX%
Recall   : XX%
F1 Score : XX%
ROC-AUC  : XX%
```

---

# 🖥️ Application Features

✅ User-friendly interface

✅ Loan approval prediction

✅ Confidence score display

✅ Real-time inference

✅ Machine Learning powered decisions

---

# 📸 Screenshots


## Home Page

![Home Page](screenshot/1st.png)

## Prediction Form

![Prediction Form](screenshot/2nd.png)

## Prediction Result

![Prediction Result](screenshot/approve.png)

![Prediction Result](screenshot/reject.png)

---

# 🔮 Future Enhancements

* XGBoost Integration
* Hyperparameter Tuning
* SHAP Explainability
* FastAPI Backend
* Docker Deployment
* AWS / Azure Deployment
* REST API Integration
* Real-Time Prediction Service

---

# 📚 Skills Demonstrated

* Data Cleaning
* Exploratory Data Analysis (EDA)
* Feature Engineering
* Classification Algorithms
* Model Evaluation
* Random Forest Modeling
* Streamlit Development
* Model Serialization
* End-to-End Machine Learning Pipeline

---

# 👨‍💻 Author

### Ashajyothi Velpula

B.Tech Computer Science Engineering

Machine Learning | Data Science | AI Engineering



⭐ If you found this project useful, consider giving it a star.
