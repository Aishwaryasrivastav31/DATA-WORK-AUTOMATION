import streamlit as st
import pandas as pd
import io

st.title("CSV to Excel Converter")

uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("CSV Data", df)

    output = io.BytesIO()
    df.to_excel(output, index=False, engine='openpyxl')
    st.download_button("Download Excel", data=output.getvalue(), file_name="output.xlsx")
