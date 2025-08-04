import streamlit as st
import fitz  # PyMuPDF
import pandas as pd
import io

st.title("PDF to Excel Converter")

uploaded_file = st.file_uploader("Upload PDF File", type=["pdf"])
if uploaded_file:
    with fitz.open(stream=uploaded_file.read(), filetype="pdf") as doc:
        text = ""
        for page in doc:
            text += page.get_text()

        lines = text.split("\n")
        df = pd.DataFrame(lines, columns=["Extracted Text"])
        st.write(df)

        output = io.BytesIO()
        df.to_excel(output, index=False, engine='openpyxl')
        st.download_button("Download Excel", data=output.getvalue(), file_name="output.xlsx")
