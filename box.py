import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import io

st.title("📦 Box Plot Generator")

uploaded_file = st.file_uploader("Upload your dataset (CSV format)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("Dataset Preview:", df.head())

    x_col = st.selectbox("Select X-axis Column", df.columns)
    y_col = st.selectbox("Select Y-axis Column", df.columns)
    title = st.text_input("Chart Title", "Box Plot")

    if st.button("Generate Chart"):
        plt.figure(figsize=(8, 5))
        sns.boxplot(x=df[x_col], y=df[y_col])
        plt.xlabel(x_col)
        plt.ylabel(y_col)
        plt.title(title)

        # Display plot
        st.pyplot(plt)

        # Save plot as JPEG
        buf = io.BytesIO()
        plt.savefig(buf, format="jpeg", dpi=300)
        buf.seek(0)

        # Download Button
        st.download_button(
            label="📥 Download Chart as JPEG",
            data=buf,
            file_name="box_plot.jpg",
            mime="image/jpeg"
        )
