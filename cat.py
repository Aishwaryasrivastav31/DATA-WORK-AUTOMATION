import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import io

st.set_page_config(page_title="Categorical Plot Generator", layout="centered")
st.title("📊 Categorical Plot Generator")

st.markdown("""
### **What is a CatPlot?**  
A **Categorical Plot** visualizes relationships between a categorical variable (X) and a numerical variable (Y).  

- **Violin Plot** 🎻 – Shows data distribution using KDE.  
- **Box Plot** 📦 – Shows quartiles & outliers.  
- **Strip Plot** 🎯 – Jittered points (scatter style).  
- **Swarm Plot** 🐝 – Non-overlapping strip plot.  
""")

# Upload CSV
uploaded_file = st.file_uploader("📂 Upload your dataset (CSV format)", type=["csv"])

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)

        if df.empty:
            st.error("The uploaded CSV is empty.")
        else:
            st.write("🔍 **Dataset Preview:**", df.head())

            all_columns = df.columns.tolist()
            numeric_columns = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

            if len(all_columns) < 2 or not numeric_columns:
                st.error("⚠️ Dataset must have at least one numeric column and two columns total.")
            else:
                x_col = st.selectbox("🛠 Select X-axis Column (Categorical)", all_columns)
                y_col = st.selectbox("📊 Select Y-axis Column (Numeric Only)", numeric_columns)

                hue_options = ["None"] + [col for col in all_columns if col not in [x_col, y_col]]
                hue_col = st.selectbox("🎨 Optional Color Grouping (Hue)", hue_options)

                chart_type = st.selectbox("📌 Select Chart Type", ["violin", "box", "strip", "swarm"])
                chart_style = st.selectbox("🎨 Select Chart Style", ["white", "dark", "whitegrid", "darkgrid", "ticks"])
                title = st.text_input("✏️ Chart Title", "Categorical Plot")
                show_legend = st.checkbox("📜 Show Legend", value=True)

                if st.button("🚀 Generate Chart"):
                    try:
                        sns.set_style(chart_style)
                        plt.figure(figsize=(10, 6))

                        selected_cols = [x_col, y_col]
                        if hue_col != "None":
                            selected_cols.append(hue_col)

                        plot_data = df[selected_cols].dropna()

                        # Ensure x and hue are treated as categorical
                        plot_data[x_col] = plot_data[x_col].astype(str)
                        if hue_col != "None":
                            plot_data[hue_col] = plot_data[hue_col].astype(str)

                        # Generate the selected chart
                        if chart_type == "violin":
                            ax = sns.violinplot(
                                data=plot_data, x=x_col, y=y_col,
                                hue=None if hue_col == "None" else hue_col,
                                dodge=True
                            )
                        elif chart_type == "box":
                            ax = sns.boxplot(
                                data=plot_data, x=x_col, y=y_col,
                                hue=None if hue_col == "None" else hue_col
                            )
                        elif chart_type == "strip":
                            ax = sns.stripplot(
                                data=plot_data, x=x_col, y=y_col,
                                hue=None if hue_col == "None" else hue_col,
                                jitter=True, dodge=True
                            )
                        elif chart_type == "swarm":
                            ax = sns.swarmplot(
                                data=plot_data, x=x_col, y=y_col,
                                hue=None if hue_col == "None" else hue_col,
                                dodge=True
                            )

                        plt.title(title)
                        plt.xticks(rotation=30, ha='right')

                        if hue_col != "None" and show_legend:
                            plt.legend(title=hue_col)
                        elif not show_legend and ax.get_legend():
                            ax.get_legend().remove()

                        st.pyplot(plt)

                        # Save and download
                        buf = io.BytesIO()
                        plt.savefig(buf, format="jpeg", dpi=300, bbox_inches='tight')
                        buf.seek(0)
                        plt.close()

                        st.download_button(
                            label="📥 Download Chart as JPEG",
                            data=buf,
                            file_name=f"{chart_type}_plot.jpg",
                            mime="image/jpeg"
                        )

                    except Exception as plot_error:
                        st.error(f"⚠️ Plot generation error: {str(plot_error)}")

    except Exception as e:
        st.error(f"⚠️ File processing error: {str(e)}")
