import streamlit as st
import pandas as pd
import json
import io

st.title("JSON to CSV Converter")

uploaded_file = st.file_uploader("Upload JSON File", type=["json"])
if uploaded_file:
    data = json.load(uploaded_file)
    df = pd.DataFrame(data)
    st.write("JSON Data", df)

    output = io.StringIO()
    df.to_csv(output, index=False)
    st.download_button("Download CSV", data=output.getvalue(), file_name="output.csv")
