import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# App title
st.title("📊 Histogram Generator")

# File uploader
uploaded_file = st.file_uploader("📂 Upload your dataset (CSV format)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("🗂️ Dataset Preview:", df.head())

    # Select numeric column for histogram
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    
    if not numeric_cols:
        st.warning("⚠️ No numeric columns found in the dataset.")
    else:
        selected_col = st.selectbox("📈 Select Column for Histogram", numeric_cols)
        bins = st.slider("🔢 Number of Bins", min_value=5, max_value=100, value=20)
        title = st.text_input("📌 Chart Title", "Histogram Chart")
        color = st.color_picker("🎨 Pick a Color", "#1f77b4")  # Color picker for histogram color

        if st.button("📊 Generate Histogram"):
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.histplot(df[selected_col], bins=bins, kde=True, color=color, ax=ax)
            ax.set_title(title)
            ax.set_xlabel(selected_col)
            ax.set_ylabel("Frequency")

            st.pyplot(fig)

