# ---------------------------------------------------
# IMPORT LIBRARIES
# ---------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Loan Classification App",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Loan Classification Using Logistic Regression")
st.markdown("Binary Classification Model (Approve / Reject Loan)")

st.markdown("---")

# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------

@st.cache_data
def load_data():
    data = pd.read_csv("train_dataset.csv.xls")  # change if needed
    return data

data = load_data()

st.subheader("📊 Dataset Preview")
st.dataframe(data.head())

# ---------------------------------------------------
# PREPROCESSING
# ---------------------------------------------------

num_cols = data.select_dtypes(include=np.number).columns
cat_cols = data.select_dtypes(include="object").columns

for col in num_cols:
    data[col] = data[col].fillna(data[col].mean())

for col in cat_cols:
    data[col] = data[col].fillna(data[col].mode()[0])

data = pd.get_dummies(data, drop_first=True)

# ---------------------------------------------------
# SPLIT FEATURES & TARGET
# ---------------------------------------------------

target_column = "Loan_Status_Y"

X = data.drop(target_column, axis=1)
y = data[target_column]

# ---------------------------------------------------
# TRAIN TEST SPLIT
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# ---------------------------------------------------
# TRAIN LOGISTIC CLASSIFICATION MODEL
# ---------------------------------------------------

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ---------------------------------------------------
# PREDICTIONS + EVALUATION
# ---------------------------------------------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)

# ---------------------------------------------------
# DISPLAY RESULTS
# ---------------------------------------------------

st.subheader("📈 Classification Model Performance")

col1, col2 = st.columns(2)

col1.metric("Accuracy Score", f"{accuracy:.2f}")

with col2:
    st.text("Confusion Matrix")
    st.write(conf_matrix)

st.text("Classification Report")
st.text(report)

# ---------------------------------------------------
# USER INPUT PREDICTION
# ---------------------------------------------------

st.subheader("🔮 Loan Approval Prediction")

st.write("Enter applicant details:")

input_data = []

for col in X.columns:
    value = st.number_input(f"{col}", value=float(X[col].mean()))
    input_data.append(value)

input_array = np.array(input_data).reshape(1, -1)

if st.button("Predict Loan Status"):
    prediction = model.predict(input_array)

    if prediction[0] == 1:
        st.success("✅ Loan Approved (Class 1)")
    else:
        st.error("❌ Loan Rejected (Class 0)")

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------

st.markdown("---")
st.markdown(" Built with Logistic Regression Classification + Streamlit")