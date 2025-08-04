import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest
import io

def handle_outliers_logic(df):
    """
    Detect and remove outliers using Isolation Forest.
    """
    iso_forest = IsolationForest(contamination=0.1)
    outliers = iso_forest.fit_predict(df.select_dtypes(include=['float64', 'int64']))
    df = df[outliers == 1]
    return df

st.title("Outlier Handling App")

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("### Original Dataset")
    st.write(df.head())
    
    df_cleaned = handle_outliers_logic(df)
    st.write("### Cleaned Dataset")
    st.write(df_cleaned.head())
    
    output = io.StringIO()
    df_cleaned.to_csv(output, index=False)
    output.seek(0)
    
    st.download_button(
        label="Download Cleaned CSV",
        data=output.getvalue(),
        file_name="cleaned_outliers.csv",
        mime="text/csv"
    )
