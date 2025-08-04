import streamlit as st
import pandas as pd

st.title("Excel to JSON Converter")

uploaded_file = st.file_uploader("Upload Excel File", type=["xlsx"])
if uploaded_file:
    df = pd.read_excel(uploaded_file)
    st.write("Excel Data", df)

    if st.button("Convert to JSON"):
        json_data = df.to_json(orient="records", indent=2)
        st.download_button("Download JSON", data=json_data, file_name="output.json")
