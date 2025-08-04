import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# App title
st.title("📊 Line Chart Generator")

# File uploader
uploaded_file = st.file_uploader("📂 Upload your dataset (CSV format)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("🗂️ Dataset Preview:", df.head())

    # Select numeric columns for line chart
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()

    if not numeric_cols:
        st.warning("⚠️ No numeric columns found in the dataset.")
    else:
        selected_col = st.selectbox("📈 Select Column for Line Chart", numeric_cols)
        x_axis_col = st.selectbox("📊 Select X-Axis Column", df.columns.tolist())
        line_style = st.selectbox("🎨 Select Line Style", ["solid", "dashed", "dotted", "dashdot"])
        title = st.text_input("📌 Chart Title", "Line Chart")
        color = st.color_picker("🎨 Pick a Color", "#1f77b4")

        if st.button("📉 Generate Line Chart"):
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.lineplot(data=df, x=x_axis_col, y=selected_col, linestyle=line_style, color=color, ax=ax)
            ax.set_title(title)
            ax.set_xlabel(x_axis_col)
            ax.set_ylabel(selected_col)

            st.pyplot(fig)
