import streamlit as st
import pandas as pd
import json
import io

st.title("JSON to Excel Converter")

uploaded_file = st.file_uploader("Upload JSON File", type=["json"])
if uploaded_file:
    data = json.load(uploaded_file)
    df = pd.DataFrame(data)
    st.write("JSON Data", df)

    output = io.BytesIO()
    df.to_excel(output, index=False, engine='openpyxl')
    st.download_button("Download Excel", data=output.getvalue(), file_name="output.xlsx")
