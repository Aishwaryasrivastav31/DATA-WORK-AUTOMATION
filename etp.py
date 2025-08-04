import streamlit as st
import pandas as pd
from fpdf import FPDF
import io

st.title("Excel to PDF Converter")

uploaded_file = st.file_uploader("Upload Excel File", type=["xlsx"])
if uploaded_file:
    df = pd.read_excel(uploaded_file)
    st.write("Excel Data", df)

    if st.button("Convert to PDF"):
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=10)

        for i, row in df.iterrows():
            row_text = ", ".join(str(val) for val in row.values)
            pdf.cell(200, 10, txt=row_text, ln=True)

        output = io.BytesIO()
        pdf.output(output)
        st.download_button("Download PDF", data=output.getvalue(), file_name="output.pdf")
