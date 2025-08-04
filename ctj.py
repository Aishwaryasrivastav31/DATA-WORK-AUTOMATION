import streamlit as st
import pandas as pd
import json

st.title("CSV to JSON Converter")

uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("CSV Data", df)

    if st.button("Convert to JSON"):
        json_data = df.to_json(orient="records", indent=2)
        st.download_button("Download JSON", data=json_data, file_name="output.json")
