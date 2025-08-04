import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
import io

# Streamlit Title
st.title("📊 Heatmap Generator")

# Heatmap description
st.markdown("""
### 📌 What is a Heatmap?
A heatmap is a **graphical representation of data** where values are shown as colors.
- 🔹 Best for **correlation analysis** between numerical features.
- 🔹 **Darker/Lighter shades** indicate the strength of relationships.
- 🔹 **Missing values?** Choose a suitable color palette!
""")

# File upload
uploaded_file = st.file_uploader("📂 Upload your dataset (CSV only)", type=["csv"])

def suggest_color_palette(df):
    """Suggests a color palette based on dataset characteristics."""
    num_cols = df.select_dtypes(include=['number']).columns

    if len(num_cols) == 0:
        return "No numerical columns found. Heatmap may not be meaningful."

    if df[num_cols].isnull().sum().sum() > 0:
        return "coolwarm (Recommended for missing values visualization)."

    correlation_matrix = df[num_cols].corr().abs().mean().mean()
    
    if correlation_matrix > 0.5:
        return "RdYlBu (Recommended for strong correlations)."
    elif correlation_matrix > 0.3:
        return "Blues (Recommended for moderate correlations)."
    else:
        return "Greens (Recommended for weak correlations)."

# If file is uploaded, process it
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    # Suggest a color palette
    suggested_palette = suggest_color_palette(df)
    st.info(f"🎨 Suggested Color Palette: **{suggested_palette}**")

    # Let user choose a color palette
    color_palette = st.selectbox(
        "🌈 Choose a Color Palette",
        options=["coolwarm", "RdYlBu", "Blues", "Greens", "magma", "viridis"],
        index=["coolwarm", "RdYlBu", "Blues", "Greens"].index(suggested_palette.split()[0])
    )

    # Heatmap Button
    if st.button("🔍 Generate Heatmap"):
        num_cols = df.select_dtypes(include=['number']).columns

        if len(num_cols) == 0:
            st.error("⚠ No numerical columns found in dataset. Heatmap cannot be generated.")
        else:
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.heatmap(df[num_cols].corr(), annot=True, cmap=color_palette, linewidths=0.5, ax=ax)
            plt.title("📊 Heatmap of Correlation Matrix")
            st.pyplot(fig)

            # Save plot as JPEG
            buf = io.BytesIO()
            fig.savefig(buf, format="jpeg", dpi=300, bbox_inches="tight")
            buf.seek(0)  # Reset buffer position
            
            plt.close(fig)  # Close figure to prevent re-rendering issues

            # 📥 Download Button
            st.download_button(
                label="📥 Download Heatmap as JPEG",
                data=buf,
                file_name="heatmap.jpg",
                mime="image/jpeg"
            )
