import streamlit as st
import pandas as pd
import seaborn as sns
import scipy.stats as stats
from statsmodels.formula.api import ols
import statsmodels.api as sm

# Function to load sample datasets
def load_sample_data(dataset_name):
    if dataset_name == "Titanic":
        return sns.load_dataset("titanic").dropna()
    elif dataset_name == "Penguins":
        return sns.load_dataset("penguins").dropna()
    elif dataset_name == "Salary":
        data = {
            "Gender": ["Male", "Female", "Male", "Female", "Male", "Female", "Male", "Female"],
            "Salary": [50000, 48000, 60000, 55000, 72000, 70000, 80000, 75000]
        }
        return pd.DataFrame(data)
    return None

# App title
st.markdown("<h1 style='text-align: center;'>📊 Significance Testing App</h1>", unsafe_allow_html=True)

# Dataset selection (no sidebar)
st.markdown("### 1️⃣ Upload Your Dataset or Choose a Sample")
col1, col2 = st.columns([2, 1])

with col1:
    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

with col2:
    sample_data_option = st.selectbox("Or select a sample dataset", ["None", "Titanic", "Penguins", "Salary"])

# Load dataset
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.success("✅ Uploaded dataset successfully!")
elif sample_data_option != "None":
    df = load_sample_data(sample_data_option)
    st.success(f"✅ Loaded sample dataset: **{sample_data_option}**")
else:
    df = None
    st.warning("⚠️ Upload a dataset or select a sample dataset.")

# If dataset is available
if df is not None:
    st.markdown("### 2️⃣ Dataset Preview")
    st.write(df.head())

    # Column selection (inside main layout)
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    if numeric_cols and categorical_cols:
        st.markdown("### 3️⃣ Select Columns for Testing")

        col1, col2 = st.columns(2)
        with col1:
            group_col = st.selectbox("Choose a categorical column (Grouping)", categorical_cols)

        with col2:
            test_col = st.selectbox("Choose a numeric column (Test Variable)", numeric_cols)

        # Perform significance testing
        if group_col and test_col:
            st.markdown("### 4️⃣ Significance Testing Results")
            st.info(f"🔍 Testing **{test_col}** grouped by **{group_col}**")

            # Get unique categories
            groups = df[group_col].unique()

            if len(groups) == 2:
                # Perform T-Test
                group1 = df[df[group_col] == groups[0]][test_col]
                group2 = df[df[group_col] == groups[1]][test_col]
                
                t_stat, p_value = stats.ttest_ind(group1, group2)
                st.write(f"**📝 T-Test Results:**")
                st.write(f"- **T-statistic:** {t_stat:.4f}")
                st.write(f"- **p-value:** {p_value:.4f}")

                if p_value < 0.05:
                    st.success("🎯 Significant difference found! (Reject null hypothesis ✅)")
                else:
                    st.warning("❌ No significant difference found (Fail to reject null hypothesis)")

            elif len(groups) > 2:
                # Perform ANOVA
                formula = f"{test_col} ~ C({group_col})"
                model = ols(formula, data=df).fit()
                anova_table = sm.stats.anova_lm(model, typ=2)

                st.write("### 📊 ANOVA Results")
                st.write(anova_table)

                p_value = anova_table["PR(>F)"][0]
                if p_value < 0.05:
                    st.success("🎯 Significant difference found between groups! (Reject null hypothesis ✅)")
                else:
                    st.warning("❌ No significant difference found (Fail to reject null hypothesis)")

            else:
                st.error("⚠️ Need at least two groups for significance testing.")
    else:
        st.error("⚠️ Dataset must have both categorical and numeric columns for testing.")
