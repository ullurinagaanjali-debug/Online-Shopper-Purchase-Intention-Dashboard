import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
st.set_page_config(page_title="Online Purchase Dashboard", layout="wide")
# Dashboard CSS Design
st.markdown("""
<style>
/* Main dashboard background */
.stApp {
    background-color: #0B1F3A;
    color: white;}
/* Main headings */
h1, h2, h3, h4 {
    color: white !important;}
/* Normal text */
p, label, span {
    color: white;}
/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #102A4C;}
/* Metric containers */
[data-testid="stMetric"] {
    background-color: #15365B;
    border: 1px solid #345477;
    padding: 15px;
    border-radius: 5px;}
/* Metric values */
[data-testid="stMetricValue"] {
    color: white !important;}
/* Buttons */
.stButton button {
    background-color: #D62828;
    color: white !important;
    border: none;
    border-radius: 4px;}
/* Input fields - White background, Black font */
.stTextInput input,
.stNumberInput input,
.stSelectbox input,
.stDateInput input {
    background-color: white !important;
    color: black !important;
    -webkit-text-fill-color: black !important;}
/* Dropdown text */
.stSelectbox div,
.stSelectbox span {
    color: black !important;}
/* Dropdown options */
[role="option"] {
    color: black !important;
    background-color: white !important;}
/* Input labels */
.stNumberInput label,
.stSelectbox label {
    color: white !important;}
/* Prediction result boxes - Black font */
[data-testid="stAlert"] {
    color: black !important;
    background-color: white !important;}
[data-testid="stAlert"] p,
[data-testid="stAlert"] div,
[data-testid="stAlert"] span {
    color: black !important;
    -webkit-text-fill-color: black !important;}
/* Dataframe */
[data-testid="stDataFrame"] {
    background-color: white;}
/* Horizontal line */
hr {
    border-color: #526B85;}
</style>
""", unsafe_allow_html=True)
# Load Dataset
@st.cache_data
    import os
def load_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(base_dir, "cleaned_online_shoppers.csv")
    return pd.read_csv(file_path)
# Load Trained Model
@st.cache_resource
def load_model():
    return joblib.load("smartshop_best_model.pkl")
# Load Model Comparison
@st.cache_data
def load_results():
    return pd.read_csv("model_comparison.csv")
df = load_data()
model = load_model()
results = load_results()
# Sidebar Navigation
st.sidebar.title("SmartShop")
st.sidebar.caption("Shopping Analytics")
page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home Dashboard",
        "Customer Analytics",
        "AI Prediction",
        "Model Performance",
        "Business Insights"])
# PAGE 1: HOME DASHBOARD
if page == "Home Dashboard":
    st.title("SmartShop AI")
    st.subheader("Online Shopper Purchase Intention Dashboard")
    total = len(df)
    purchases = int((df["Revenue"] == True).sum())
    non_purchases = total - purchases
    conversion = purchases / total * 100
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Sessions", f"{total:,}")
    c2.metric("Purchases", f"{purchases:,}")
    c3.metric("Non-Purchases", f"{non_purchases:,}")
    c4.metric("Conversion Rate", f"{conversion:.2f}%")
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Purchase Distribution")
        counts = df["Revenue"].value_counts().reindex(
            [False, True], fill_value=0)
        fig, ax = plt.subplots()
        ax.pie(
            counts,
            labels=["No Purchase", "Purchase"],
            autopct="%1.1f%%",
            startangle=90)
        st.pyplot(fig)
        plt.close(fig)
    with col2:
        st.subheader("Monthly Sessions")
        fig, ax = plt.subplots()
        df.groupby("Month").size().plot(
            kind="bar", ax=ax)
        ax.set_ylabel("Sessions")
        st.pyplot(fig)
        plt.close(fig)
# PAGE 2: CUSTOMER ANALYTICS
elif page == "Customer Analytics":
    st.title("Customer Behaviour")
    st.subheader("Visitor Type Conversion Rate")
    visitor = df.groupby("VisitorType")["Revenue"].mean() * 100
    st.bar_chart(visitor)
    st.subheader("Monthly Conversion Rate")
    monthly = df.groupby("Month")["Revenue"].mean() * 100
    st.bar_chart(monthly)
    st.subheader("Bounce Rate by Purchase")
    bounce = df.groupby("Revenue")["BounceRates"].mean()
    st.bar_chart(bounce)
    st.subheader("Exit Rate by Purchase")
    exit_rate = df.groupby("Revenue")["ExitRates"].mean()
    st.bar_chart(exit_rate)
# PAGE 3: AI PREDICTION
elif page == "AI Prediction":
    st.title("Purchase Intention Prediction")
    st.write("Enter visitor session details below.")
    features = df.drop(columns=["Revenue"])
    input_data = {}
    with st.form("prediction_form"):
        for col in features.columns:
            if pd.api.types.is_bool_dtype(features[col]):
                input_data[col] = st.selectbox(
                    col, [False, True])
            elif pd.api.types.is_numeric_dtype(features[col]):
                input_data[col] = st.number_input(
                    col,
                    value=float(features[col].median()))
            else:
                input_data[col] = st.selectbox(
                    col,
                    features[col].dropna().unique().tolist())
        submitted = st.form_submit_button("Predict Purchase")
    if submitted:
        input_df = pd.DataFrame([input_data])
        input_df = input_df[features.columns]
        prediction = model.predict(input_df)[0]
        st.divider()
        st.subheader("Prediction Result")
        if prediction == True:
            st.success("Likely to Purchase")
        else:
            st.warning("Unlikely to Purchase")
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_df)[0]
            classes = list(model.classes_)
            if True in classes:
                purchase_index = classes.index(True)
                probability = probabilities[purchase_index] * 100
                st.metric("Purchase Probability",f"{probability:.2f}%")
# PAGE 4: MODEL PERFORMANCE
elif page == "Model Performance":
    st.title("Machine Learning Model Performance")
    st.dataframe(results,use_container_width=True)
    st.subheader("Model Comparison")
    if "Accuracy" in results.columns:
        st.bar_chart(results.set_index("Model")["Accuracy"])
        best = results.loc[results["Accuracy"].idxmax()]
        st.success(f"Best Model: {best['Model']} | "f"Accuracy: {best['Accuracy']:.2%}")
# PAGE 5: BUSINESS INSIGHTS
elif page == "Business Insights":
    st.title("Business Intelligence & Insights")
    monthly = df.groupby("Month")["Revenue"].mean() * 100
    visitor = df.groupby("VisitorType")["Revenue"].mean() * 100
    st.subheader("Monthly Conversion Rate")
    st.bar_chart(monthly)
    st.subheader("Visitor Type Conversion Rate")
    st.bar_chart(visitor)
    st.success(f"Highest conversion month: {monthly.idxmax()}")
    st.success(f"Highest conversion visitor type: {visitor.idxmax()}")
    st.info("Recommendation: Focus on visitor segments ""with higher historical purchase conversion.")
