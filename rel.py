import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import io

# 📈 Title
st.title("📈 Relational Plot Generator")

st.markdown("""
### **What is a RelPlot?**  
A **RelPlot (Relational Plot)** in Seaborn helps visualize relationships between  
**two numerical variables (X & Y-axis)**.  

- **Scatter Plot** 📍 – Shows individual data points.  
- **Line Plot** 📈 – Connects points to show trends over time.  
""")

# 📂 File Upload
uploaded_file = st.file_uploader("📂 Upload your dataset (CSV format)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("📋 Dataset Preview")
    st.dataframe(df.head())

    # 🔹 Select Columns
    x_col = st.selectbox("🛠 Select X-axis Column", df.columns)
    y_col = st.selectbox("📊 Select Y-axis Column", df.columns)

    # 📌 Select Chart Type
    chart_type = st.selectbox("📌 Select Chart Type", ["scatter", "line"])

    # 🎨 Select Style (only darkgrid & whitegrid)
    chart_styles = ["darkgrid", "whitegrid"]
    chart_style = st.selectbox("🎨 Select Chart Style", chart_styles)

    # ✏️ Chart Title
    title = st.text_input("✏️ Chart Title", "Relational Plot")

    # 🚀 Generate Chart
    if st.button("🚀 Generate Chart"):
        sns.set_style(chart_style)  # Apply selected chart style

        # Create the relational plot
        g = sns.relplot(x=x_col, y=y_col, kind=chart_type, data=df, height=5, aspect=1.8)
        g.fig.suptitle(title)  # Set the title

        # Fix X-label overlap
        g.set_xticklabels(rotation=30, ha="right")

        # Display Plot
        st.pyplot(g.figure)

        # Save as JPEG
        buf = io.BytesIO()
        g.fig.savefig(buf, format="jpeg", dpi=300, bbox_inches="tight")
        buf.seek(0)  # Reset buffer position
        
        plt.close(g.fig)  # Close figure to prevent re-rendering issues

        # 📥 Download Button
        st.download_button(
            label="📥 Download Chart as JPEG",
            data=buf,
            file_name="relational_plot.jpg",
            mime="image/jpeg"
        )
