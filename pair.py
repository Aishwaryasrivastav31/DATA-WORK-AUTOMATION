import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import io

st.set_page_config(page_title="📊 Pair Plot Generator", layout="wide")

st.title("📊 Pair Plot Generator")

# Upload dataset
uploaded_file = st.file_uploader("Upload your dataset (CSV format)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("📋 Dataset Preview")
    st.dataframe(df.head())

    # Select numeric columns
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    
    if len(numeric_cols) < 2:
        st.warning("⚠️ Not enough numeric columns for a pair plot.")
    else:
        st.subheader("⚙️ Pair Plot Options")
        use_kde = st.checkbox("Enable KDE (Kernel Density Estimation)")
        
        if st.button("Generate Pair Plot"):
            st.subheader("📊 Generated Pair Plot")
            fig = sns.pairplot(df[numeric_cols], diag_kind="kde" if use_kde else "hist")
            st.pyplot(fig)

            # Save plot to a file
            buffer = io.BytesIO()
            fig.savefig(buffer, format="png", bbox_inches="tight")
            buffer.seek(0)

            # Download button
            st.download_button(
                label="📥 Download Pair Plot",
                data=buffer,
                file_name="pair_plot.png",
                mime="image/png"
            )
