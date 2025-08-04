import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import io

# 📊 Title
st.title("📊 Bar Chart Generator")

# 📂 File Upload Section
uploaded_file = st.file_uploader("📂 Upload your dataset (CSV format)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("📋 Dataset Preview")
    st.dataframe(df.head())

    # 🔹 Select Columns
    x_col = st.selectbox("🔍 Select X-axis Column", df.columns)
    y_col = st.selectbox("🔍 Select Y-axis Column", df.columns)

    # 📌 Options
    horizontal = st.checkbox("📏 Display Horizontal Bar Chart")
    title = st.text_input("📌 Chart Title", "Bar Chart")

    # 🎯 Generate Chart
    if st.button("📊 Generate Chart"):
        fig, ax = plt.subplots(figsize=(8, 5))

        if horizontal:
            sns.barplot(x=df[y_col], y=df[x_col], ax=ax)
            ax.set_xlabel(y_col)
            ax.set_ylabel(x_col)
        else:
            sns.barplot(x=df[x_col], y=df[y_col], ax=ax)
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)

        ax.set_title(title)
        st.pyplot(fig)

        # Save Chart as PNG
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
        buf.seek(0)  # Reset buffer position
        
        plt.close(fig)  # Close the figure to prevent re-rendering issues

        # 📥 Download Button
        st.download_button(
            label="📥 Download Chart as PNG",
            data=buf,
            file_name="bar_chart.png",
            mime="image/png"
        )
