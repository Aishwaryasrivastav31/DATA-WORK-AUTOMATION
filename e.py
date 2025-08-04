import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from ydata_profiling import ProfileReport
from streamlit_pandas_profiling import st_profile_report
import io
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Page configuration
st.set_page_config(
    page_title="Enhanced EDA Explorer",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Enhanced EDA Explorer")
st.markdown("*Comprehensive Exploratory Data Analysis with visualization & reports*")

# File Upload
uploaded_file = st.file_uploader("Upload your dataset (CSV)", type=["csv"])

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
        
        # Dataset Overview
        st.header("📋 Dataset Overview")
        st.write(f"**Shape:** {df.shape[0]} rows, {df.shape[1]} columns")
        st.dataframe(df.head())

        # Missing Values
        st.header("❓ Missing Values")
        missing_df = pd.DataFrame(df.isna().sum(), columns=['Missing Values'])
        missing_df['Percentage'] = (missing_df['Missing Values'] / len(df)) * 100
        st.dataframe(missing_df)
        
        # Handling Missing Values
        df.fillna(df.median(numeric_only=True), inplace=True)
        st.write("✅ Missing values handled by median imputation.")
        
        # Univariate Analysis
        st.header("📊 Univariate Analysis")
        numeric_cols = df.select_dtypes(include=['number']).columns
        selected_num_col = st.selectbox("Select numeric column for univariate analysis", numeric_cols)
        
        fig, ax = plt.subplots()
        sns.histplot(df[selected_num_col], kde=True)
        st.pyplot(fig)
        
        # Bivariate Analysis
        st.header("📈 Bivariate Analysis")
        selected_col_x = st.selectbox("Select X-axis column", numeric_cols, key='x')
        selected_col_y = st.selectbox("Select Y-axis column", numeric_cols, key='y')
        
        fig, ax = plt.subplots()
        sns.scatterplot(x=df[selected_col_x], y=df[selected_col_y])
        st.pyplot(fig)
        
        # Multivariate Analysis
        st.header("🔄 Multivariate Analysis (PCA)")
        pca_cols = df.select_dtypes(include=['number']).dropna().columns
        if len(pca_cols) > 1:
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(df[pca_cols])
            pca = PCA(n_components=2)
            pca_result = pca.fit_transform(scaled_data)
            pca_df = pd.DataFrame(pca_result, columns=['PCA1', 'PCA2'])
            
            fig, ax = plt.subplots()
            sns.scatterplot(x=pca_df['PCA1'], y=pca_df['PCA2'])
            st.pyplot(fig)
        else:
            st.warning("Not enough numeric columns for PCA.")
        
        # Outlier Detection & Handling
        st.header("🚨 Outlier Detection & Handling")
        outlier_cols = {}
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
            if not outliers.empty:
                outlier_cols[col] = len(outliers)
                df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])
                df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
        
        st.write("**Outliers Detected & Handled:**")
        st.dataframe(pd.DataFrame(list(outlier_cols.items()), columns=['Column', 'Outlier Count']))
        
        # Data Transformation
        st.header("🔄 Data Transformation")
        transformation_type = st.selectbox("Select Transformation", ["None", "Log", "Standard Scaling", "Min-Max Scaling"])
        if transformation_type != "None":
            transformed_df = df.copy()
            if transformation_type == "Log":
                transformed_df[numeric_cols] = np.log1p(transformed_df[numeric_cols])
            elif transformation_type == "Standard Scaling":
                scaler = StandardScaler()
                transformed_df[numeric_cols] = scaler.fit_transform(transformed_df[numeric_cols])
            elif transformation_type == "Min-Max Scaling":
                scaler = MinMaxScaler()
                transformed_df[numeric_cols] = scaler.fit_transform(transformed_df[numeric_cols])
            st.dataframe(transformed_df.head())
        
        # Full EDA Report
        if st.button("Generate Full EDA Report"):
            with st.spinner('Generating report...'):
                profile = ProfileReport(df, explorative=True)
                report_html = profile.to_html()
                st_profile_report(profile)
                
                # Allow Download
                report_bytes = io.BytesIO()
                report_bytes.write(report_html.encode('utf-8'))
                report_bytes.seek(0)
                st.download_button("Download EDA Report", report_bytes, "EDA_Report.html", "text/html")
    
    except Exception as e:
        st.error(f"Error processing file: {str(e)}")
else:
    st.info("Please upload a CSV file to begin analysis.")
