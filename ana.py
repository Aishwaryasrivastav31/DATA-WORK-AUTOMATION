import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import LabelEncoder, StandardScaler
from pycaret.classification import *
from pycaret.regression import *

# Set page config
st.set_page_config(page_title="Streamlined Data Analysis Pipeline", layout="wide")

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'cleaned_df' not in st.session_state:
    st.session_state.cleaned_df = None

# Function to handle missing values
def handle_missing_values(df):
    for col in df.columns:
        if df[col].isnull().any():
            if df[col].dtype in ['int64', 'float64']:
                df[col].fillna(df[col].median(), inplace=True)
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)
    return df

# Function to detect and handle outliers using IQR
def handle_outliers(df):
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
    return df

# Function to encode categorical variables
def encode_categorical(df):
    le = LabelEncoder()
    for col in df.select_dtypes(include=['object', 'category']).columns:
        df[col] = le.fit_transform(df[col].astype(str))
    return df

# Main app
st.title("Streamlined Data Analysis Pipeline")

# Step 1: Data Upload
st.header("1. Upload Dataset")
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
if uploaded_file and st.session_state.df is None:
    st.session_state.df = pd.read_csv(uploaded_file)
    st.success("Dataset uploaded successfully!")
    st.write("Dataset Preview:")
    st.write(st.session_state.df.head())

# Proceed if dataset is loaded
if st.session_state.df is not None:
    df = st.session_state.df.copy()

    # Step 2: Data Cleaning
    st.header("2. Data Cleaning")
    if st.session_state.cleaned_df is None:
        with st.spinner("Cleaning data..."):
            # Handle missing values
            df = handle_missing_values(df)
            st.write("Missing values handled (filled with median for numeric, mode for categorical).")

            # Handle outliers
            df = handle_outliers(df)
            st.write("Outliers removed using IQR method.")

            # Handle duplicates
            initial_rows = df.shape[0]
            df = df.drop_duplicates(keep='first')
            st.write(f"Removed {initial_rows - df.shape[0]} duplicate rows.")

            # Store cleaned dataset
            st.session_state.cleaned_df = df

    st.write("Cleaned Dataset Preview:")
    st.write(st.session_state.cleaned_df.head())
    st.write(f"Cleaned Dataset Shape: {st.session_state.cleaned_df.shape}")

    # Step 3: Visualization
    st.header("3. Visualization")
    st.subheader("Distribution Plots")
    numeric_cols = st.session_state.cleaned_df.select_dtypes(include=['int64', 'float64']).columns
    if len(numeric_cols) > 0:
        plot_col = st.selectbox("Select column for distribution plot", numeric_cols)
        if st.button("Generate Distribution Plot"):
            fig, ax = plt.subplots()
            sns.histplot(st.session_state.cleaned_df[plot_col], kde=True, ax=ax)
            st.pyplot(fig)
    else:
        st.warning("No numeric columns available for distribution plots.")

    st.subheader("Correlation Matrix")
    if st.button("Generate Correlation Matrix"):
        fig, ax = plt.subplots()
        sns.heatmap(st.session_state.cleaned_df[numeric_cols].corr(), annot=True, cmap='coolwarm', ax=ax)
        st.pyplot(fig)

    # Step 4: Hypothesis Testing
    st.header("4. Hypothesis Testing")
    if len(numeric_cols) >= 2:
        col1 = st.selectbox("Select first column", numeric_cols, key="col1")
        col2 = st.selectbox("Select second column", numeric_cols, key="col2")
        if col1 != col2 and st.button("Perform T-test"):
            t_stat, p_value = stats.ttest_ind(st.session_state.cleaned_df[col1], st.session_state.cleaned_df[col2])
            st.write(f"T-statistic: {t_stat:.4f}, P-value: {p_value:.4f}")
            if p_value < 0.05:
                st.write("Reject null hypothesis: Significant difference between groups.")
            else:
                st.write("Fail to reject null hypothesis: No significant difference.")
    else:
        st.warning("Need at least two numeric columns for hypothesis testing.")

    # Step 5: AutoML with PyCaret
    st.header("5. AutoML with PyCaret")
    target_col = st.selectbox("Select target column", st.session_state.cleaned_df.columns)
    problem_type = st.selectbox("Problem type", ["Classification", "Regression"])
    if st.button("Run AutoML"):
        with st.spinner("Running PyCaret..."):
            # Encode and scale data for ML
            ml_df = st.session_state.cleaned_df.copy()
            ml_df = encode_categorical(ml_df)
            numeric_cols = ml_df.select_dtypes(include=['int64', 'float64']).columns
            if len(numeric_cols) > 0:
                scaler = StandardScaler()
                ml_df[numeric_cols] = scaler.fit_transform(ml_df[numeric_cols])

            # Run PyCaret
            try:
                if problem_type == "Classification":
                    setup(data=ml_df, target=target_col, silent=True, verbose=False)
                    best_model = compare_models()
                    st.write("Best Classification Model:", best_model)
                elif problem_type == "Regression":
                    setup(data=ml_df, target=target_col, silent=True, verbose=False)
                    best_model = compare_models()
                    st.write("Best Regression Model:", best_model)
                st.success("AutoML completed!")
            except Exception as e:
                st.error(f"AutoML failed: {str(e)}")

    # Download Cleaned Dataset
    st.header("6. Download Cleaned Dataset")
    csv = st.session_state.cleaned_df.to_csv(index=False)
    st.download_button(
        label="Download Cleaned CSV",
        data=csv,
        file_name="cleaned_dataset.csv",
        mime="text/csv"
    )

else:
    st.info("Please upload a CSV dataset to begin.")