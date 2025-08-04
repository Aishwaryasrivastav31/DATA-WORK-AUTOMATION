import pandas as pd
import streamlit as st
import numpy as np
import io

class OutlierHandler:
    def __init__(self, df):
        self.df = df.copy()  # Work on a copy to avoid modifying the original

    def detect_outliers_iqr(self, column):
        """Detect outliers using the IQR method."""
        Q1 = self.df[column].quantile(0.25)
        Q3 = self.df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        self.df['Outlier'] = (self.df[column] < lower_bound) | (self.df[column] > upper_bound)
        return self.df.copy(), lower_bound, upper_bound

    def detect_outliers_zscore(self, column, threshold=3):
        """Detect outliers using the Z-Score method."""
        mean = self.df[column].mean()
        std = self.df[column].std()
        if std == 0:
            self.df['Outlier'] = False
            return self.df.copy(), mean, mean
        z_scores = (self.df[column] - mean) / std
        self.df['Outlier'] = abs(z_scores) > threshold
        return self.df.copy(), mean - threshold * std, mean + threshold * std

    def drop_outliers(self):
        """Drop rows marked as outliers and remove 'Outlier' column."""
        return self.df[self.df['Outlier'] == False].drop(columns=['Outlier'], errors='ignore')

    def cap_outliers(self, column, lower_bound, upper_bound):
        """Cap outliers by replacing extreme values with bounds."""
        self.df.loc[self.df[column] < lower_bound, column] = lower_bound
        self.df.loc[self.df[column] > upper_bound, column] = upper_bound
        return self.df.drop(columns=['Outlier'], errors='ignore')

# Cache file loading
@st.cache_data
def load_file(file):
    if file.name.endswith('.csv'):
        return pd.read_csv(file)
    elif file.name.endswith('.xlsx'):
        return pd.read_excel(file)
    else:
        raise ValueError("Unsupported file format. Please upload a .csv or .xlsx file.")

# Streamlit App
st.title("📊 Outlier Detection & Handling")

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'outlier_info' not in st.session_state:
    st.session_state.outlier_info = None
if 'cleaned_df' not in st.session_state:
    st.session_state.cleaned_df = None
if 'stage' not in st.session_state:
    st.session_state.stage = 'upload'  # Track app stage: 'upload', 'detected', 'handled'

# File Upload
uploaded_file = st.file_uploader("📂 Upload a CSV or Excel file", type=['csv', 'xlsx'], key="file_uploader")

if uploaded_file is not None:
    try:
        # Load file and reset state
        st.session_state.df = load_file(uploaded_file)
        st.session_state.outlier_info = None
        st.session_state.cleaned_df = None
        st.session_state.stage = 'upload'

        st.write("### 🔍 Data Preview:")
        st.dataframe(st.session_state.df.head())

        # Select numerical column
        numeric_columns = st.session_state.df.select_dtypes(include=['int64', 'float64']).columns.tolist()
        if not numeric_columns:
            st.warning("⚠️ No numerical columns found in the uploaded file.")
            st.stop()

        selected_column = st.selectbox("📊 Select a Numerical Column", numeric_columns, key="column_select")

        # Select method
        method = st.radio("🛠 Detection Method:", ["IQR", "Z-Score"], key="method_radio")

        # Z-Score threshold
        z_threshold = 3.0
        if method == "Z-Score":
            z_threshold = st.slider("Z-Score Threshold", 1.0, 5.0, 3.0, 0.1, key="z_threshold")

        if st.button("🚀 Detect Outliers", key="detect_button"):
            handler = OutlierHandler(st.session_state.df)
            if method == "IQR":
                df_with_outliers, lower_bound, upper_bound = handler.detect_outliers_iqr(selected_column)
            else:
                df_with_outliers, lower_bound, upper_bound = handler.detect_outliers_zscore(selected_column, z_threshold)

            # Store state
            st.session_state.outlier_info = {
                'df': df_with_outliers.copy(),
                'lower_bound': lower_bound,
                'upper_bound': upper_bound,
                'selected_column': selected_column
            }
            st.session_state.stage = 'detected'

        # Display outliers if detected
        if st.session_state.stage == 'detected' and st.session_state.outlier_info:
            outlier_rows = st.session_state.outlier_info['df'][st.session_state.outlier_info['df']['Outlier']]
            outlier_count = len(outlier_rows)
            st.write(f"⚠️ **Outliers in '{selected_column}':** {outlier_count}")

            if outlier_count > 0:
                st.write("### 🔍 Outlier Rows:")
                st.dataframe(outlier_rows)

                action = st.radio("📌 Handle Outliers:", ["Drop Outliers", "Cap Outliers"], key="action_radio")

                if st.button("✅ Apply Changes", key="apply_button"):
                    handler = OutlierHandler(st.session_state.outlier_info['df'])
                    if action == "Drop Outliers":
                        st.session_state.cleaned_df = handler.drop_outliers()
                        st.success("✅ Outliers dropped successfully!")
                    else:
                        st.session_state.cleaned_df = handler.cap_outliers(
                            st.session_state.outlier_info['selected_column'],
                            st.session_state.outlier_info['lower_bound'],
                            st.session_state.outlier_info['upper_bound']
                        )
                        st.success(f"✅ Outliers in '{selected_column}' capped at [{st.session_state.outlier_info['lower_bound']:.2f}, {st.session_state.outlier_info['upper_bound']:.2f}]!")

                    st.session_state.stage = 'handled'

                    # Display cleaned data
                    st.write("### ✅ Cleaned Data Preview:")
                    st.dataframe(st.session_state.cleaned_df.head())

                    # Download button
                    buffer = io.BytesIO()
                    st.session_state.cleaned_df.to_csv(buffer, index=False)
                    buffer.seek(0)
                    st.download_button(
                        label="📥 Download Cleaned CSV",
                        data=buffer,
                        file_name="cleaned_data_no_outliers.csv",
                        mime="text/csv",
                        key="download_button"
                    )
            else:
                st.success("🎉 No outliers found!")
                st.session_state.stage = 'handled'
    except Exception as e:
        st.error(f"Error: {e}")
else:
    st.info("Please upload a CSV or Excel file.")