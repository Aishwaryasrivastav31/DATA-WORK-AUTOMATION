import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import io

st.title("🥧 Pie Chart Generator")

st.markdown("""
### 📌 What is a Pie Chart?
A **pie chart** is a circular statistical graph, where each slice represents a proportion of a whole.  
It is **best used** for:  
- ✅ **Showing percentage distributions**  
- ✅ **Visualizing categorical data**  
- ✅ **Comparing parts of a whole**  
❌ Not ideal for large datasets with many categories.  
""")

uploaded_file = st.file_uploader("📂 Upload your dataset (CSV format)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("📊 **Dataset Preview:**", df.head())

    
    col = st.selectbox("🔍 Select Column for Pie Chart", df.columns)

    color_options = {
        "coolwarm": "coolwarm",
        "viridis": "viridis",
        "plasma": "plasma",
        "Set3": "Set3",
        "Pastel1": "Pastel1",
        "Dark2": "Dark2"
    }
    
    color_palette = st.selectbox("🎨 Choose a Color Palette", list(color_options.keys()))

   
    title = st.text_input("📌 Chart Title", "Pie Chart")

    if st.button("📊 Generate Chart"):
        fig, ax = plt.subplots(figsize=(7, 7))

        # Generate Pie Chart with legend
        df[col].value_counts().plot.pie(
            autopct="%.1f%%", 
            cmap=color_options[color_palette], 
            legend=True, 
            startangle=90,
            ax=ax
        )

        ax.set_title(title)
        ax.set_ylabel("") 
        st.pyplot(fig)
        buf = io.BytesIO()
        fig.savefig(buf, format="jpeg", dpi=300, bbox_inches="tight")
        buf.seek(0) 
        
        plt.close(fig)  

        st.download_button(
            label="📥 Download Chart as JPEG",
            data=buf,
            file_name="pie_chart.jpg",
            mime="image/jpeg"
        )
