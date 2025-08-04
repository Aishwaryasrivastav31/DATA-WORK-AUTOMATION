import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import io

st.title("🔵 Scatter Plot Generator with Color Mapping")

# File uploader
uploaded_file = st.file_uploader("📂 Upload your dataset (CSV format)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("### 📊 Dataset Preview")
    st.write(df.head())

    # Select columns
    x_col = st.selectbox("📌 Select X-axis Column", df.columns)
    y_col = st.selectbox("📌 Select Y-axis Column", df.columns)

    # Allow selecting a column for color (including all columns + None option)
    color_col = st.selectbox("🎨 Select Color Column (Optional)", ["None"] + list(df.columns))

    title = st.text_input("📝 Chart Title", "Scatter Plot")

    if st.button("📈 Generate Chart"):
        fig, ax = plt.subplots(figsize=(8, 5))

        # Convert non-numeric columns to numeric for coloring
        if color_col != "None":
            if not pd.api.types.is_numeric_dtype(df[color_col]):
                df[color_col] = df[color_col].astype("category").cat.codes  # Convert categories to numbers

            scatter = ax.scatter(df[x_col], df[y_col], c=df[color_col], cmap="viridis", alpha=0.7)
            plt.colorbar(scatter, label=color_col)
        else:
            sns.scatterplot(x=df[x_col], y=df[y_col], ax=ax)

        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(title)

        st.pyplot(fig)

        # Save chart to a JPEG file
        buf = io.BytesIO()
        fig.savefig(buf, format="jpeg", dpi=300)
        buf.seek(0)

        # Provide a download button
        st.download_button(
            label="📥 Download Chart as JPEG",
            data=buf,
            file_name="scatter_plot.jpg",
            mime="image/jpeg"
        )
