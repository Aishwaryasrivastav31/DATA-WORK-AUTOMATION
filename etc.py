import streamlit as st
import pandas as pd
import io

st.title("Excel to CSV Converter")

uploaded_file = st.file_uploader("Upload Excel File", type=["xlsx"])
if uploaded_file:
    df = pd.read_excel(uploaded_file)
    st.write("Excel Data", df)

    output = io.StringIO()
    df.to_csv(output, index=False)
    st.download_button("Download CSV", data=output.getvalue(), file_name="output.csv")
