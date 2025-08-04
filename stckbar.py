import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.title("📊 Stacked Bar Chart Generator")

uploaded_file = st.file_uploader("Upload your dataset (CSV format)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("Dataset Preview:", df.head())

    x_col = st.selectbox("Select X-axis Column", df.columns)
    y_col = st.selectbox("Select Y-axis Column", df.columns)
    title = st.text_input("Chart Title", "Stacked Bar Chart")

    if st.button("Generate Chart"):
        df_pivot = df.pivot_table(index=x_col, columns=y_col, aggfunc='size', fill_value=0)
        df_pivot.plot(kind='bar', stacked=True, figsize=(8, 5))
        plt.xlabel(x_col)
        plt.ylabel("Count")
        plt.title(title)
        st.pyplot(plt)
