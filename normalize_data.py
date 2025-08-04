import streamlit as st
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Streamlit app title
st.title("Data Normalization")

# File uploader
uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    # Read CSV
    df = pd.read_csv(uploaded_file)

    # Display original dataset
    st.subheader("Original Dataset")
    st.write(df)

    # Select only numeric columns for normalization
    numeric_cols = df.select_dtypes(include=['number']).columns
    scaler = MinMaxScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    # Display normalized dataset
    st.subheader("Dataset after Normalization")
    st.write(df)

    # Convert DataFrame to CSV for download
    csv_normalized = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Normalized CSV",
        data=csv_normalized,
        file_name="normalized_dataset.csv",
        mime="text/csv"
    )
