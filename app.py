
import streamlit as st
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎫",
    layout="centered"
)

st.title("🎫 HelpDesk AI")

st.write(
    "Welcome to HelpDesk AI! This beginner-friendly machine learning "
    "app analyzes support requests and predicts whether they belong "
    "to Technology, Billing, or Account Access."
)

st.divider()


# --------------------------------------------------
# Load Dataset
# --------------------------------------------------

DATA_PATH = Path(__file__).parent / "tickets.csv"

if not DATA_PATH.exists():
    st.error(
        "The tickets.csv file could not be found. "
        "Please place tickets.csv in the same folder as app.py."
    )
    st.stop()


@st.cache_data
def load_data(csv_contents):
    from io import StringIO
    return pd.read_csv(StringIO(csv_contents))


try:
    csv_contents = DATA_PATH.read_text(encoding="utf-8")
    df = load_data(csv_contents)

except Exception:
    st.error(
        "There was a problem reading tickets.csv. "
        "Please check that it is a valid CSV file."
    )
    st.stop()


# --------------------------------------------------
# Validate Dataset
# --------------------------------------------------

required_columns = ["request", "category"]

if not all(column in df.columns for column in required_columns):
    st.error(
        "Invalid dataset: tickets.csv must contain "
        "the columns 'request' and 'category'."
    )
    st.stop()

if df[required_columns].isna().any().any():
    st.error(
        "Invalid dataset: requests and categories "
        "cannot contain missing values."
    )
    st.stop()

if (
    df["request"].astype(str).str.strip().eq("").any()
    or df["category"].astype(str).str.strip().eq("").any()
):
    st.error(
        "Invalid dataset: requests and categories "
        "cannot contain blank values."
    )
    st.stop()

expected_counts = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

actual_counts = df["category"].value_counts().to_dict()

if len(df) != 90 or actual_counts != expected_counts:
    st.error(
        "Invalid dataset: the CSV must contain exactly "
        "90 requests, with 30 Technology, 30 Billing, "
        "and 30 Account Access requests."
    )
    st.stop()


# --------------------------------------------------
# Display Dataset Information
# --------------------------------------------------

st.header("📊 Dataset Overview")

st.write("Our model learns from 90 fictional support requests.")

counts = (
    df["category"]
    .value_counts()
    .reindex(["Technology", "Billing", "Account Access"])
)

col1, col2, col3 = st.columns(3)

col1.metric("Technology", counts["Technology"])
col2.metric("Billing", counts["Billing"])
col3.metric("Account Access", counts["Account Access"])

st.divider()


# --------------------------------------------------
# Train and Evaluate Model
# --------------------------------------------------

@st.cache_resource
def train_model(csv_contents):

    from io import StringIO

    data = pd.read_csv(StringIO(csv_contents))

    X = data["request"]
    y = data["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


model, accuracy, test_examples = train_model(csv_contents)


# --------------------------------------------------
# Model Performance
# --------------------------------------------------

st.header("🤖 Model Performance")

col1, col2 = st.columns(2)

col1.metric(
    "Test Accuracy",
    f"{accuracy:.1%}"
)

col2.metric(
    "Test Examples",
    test_examples
)

st.caption(
    "Accuracy measures performance on fictional test data. "
    "It does not represent confidence in an individual prediction."
)

st.divider()


# --------------------------------------------------
# Classify Support Requests
# --------------------------------------------------

st.header("🔎 Classify a Support Request")

st.write(
    "Enter a support request below and let the AI predict "
    "which department should handle it."
)

user_request = st.text_area(
    "Enter your support request:",
    height=160,
    placeholder=(
        "Example: My laptop keeps freezing whenever "
        "I open multiple applications."
    )
)

if st.button("🚀 Classify Request", use_container_width=True):

    if not user_request.strip():

        st.warning(
            "Please enter a support request before clicking classify."
        )

    else:

        prediction = model.predict([user_request.strip()])[0]

        st.success("Classification Complete!")

        st.subheader("Predicted Category")

        if prediction == "Technology":
            st.info("💻 Technology")

        elif prediction == "Billing":
            st.info("💳 Billing")

        elif prediction == "Account Access":
            st.info("🔐 Account Access")


st.divider()


# --------------------------------------------------
# Example Requests
# --------------------------------------------------

st.header("💡 Example Support Requests")

st.write("Try entering one of these requests into the text box:")

st.markdown("""
**Example 1 – Technology**

My computer keeps restarting whenever I open an application.

**Example 2 – Billing**

I was charged twice for the same monthly subscription.

**Example 3 – Account Access**

I forgot my password and cannot sign in to my account.
""")


st.divider()


# --------------------------------------------------
# How It Works
# --------------------------------------------------

st.header("⚙️ How It Works")

st.markdown("""
1. **Load the Data:** The app reads 90 fictional support requests from tickets.csv.

2. **Split the Data:** The dataset is divided into 80% training data and 20% testing data.

3. **Convert Text:** TF-IDF converts written requests into numerical features that the model can understand.

4. **Train the Model:** Logistic Regression learns patterns from the training requests.

5. **Make Predictions:** The trained model predicts a category for each new support request.

6. **Evaluate Performance:** Test accuracy measures how often the model correctly classifies the fictional test requests.
""")


st.divider()


# --------------------------------------------------
# Disclaimer
# --------------------------------------------------

st.warning(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. "
    "Unrelated requests may still receive a category."
)

st.caption("HelpDesk AI | Beginner Machine Learning Project")
