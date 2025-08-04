import pandas as pd
import streamlit as st
import io
from sklearn.preprocessing import MinMaxScaler, StandardScaler

class DataNormalizer:
    def __init__(self, df):
        self.df = df

    def normalize_data(self, norm_type):
        """Applies normalization using the specified norm."""
        numeric_columns = self.df.select_dtypes(include=['int64', 'float64']).columns

        if norm_type == "minmax":
            scaler = MinMaxScaler()
        elif norm_type == "zscore":
            scaler = StandardScaler()
        else:
            raise ValueError("Invalid normalization type. Choose 'minmax' or 'zscore'.")

        # Apply normalization to numeric columns
        self.df[numeric_columns] = scaler.fit_transform(self.df[numeric_columns])
        return self.df

# Streamlit App
st.title("📊 Data Normalization")

uploaded_file = st.file_uploader("📂 Upload a CSV file", type=['csv'])
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("### 🔍 Data Preview:")
    st.dataframe(df.head())

    norm_type = st.selectbox("⚙️ Select Normalization Type:", ["minmax", "zscore"])

    if st.button("🚀 Apply Normalization"):
        normalizer = DataNormalizer(df.copy())
        normalized_df = normalizer.normalize_data(norm_type)

        st.write("### ✅ Normalized Data:")
        st.dataframe(normalized_df.head())

        # Download Button
        buffer = io.BytesIO()
        normalized_df.to_csv(buffer, index=False)
        buffer.seek(0)
        st.download_button(
            label="📥 Download Normalized Data",
            data=buffer,
            file_name="normalized_data.csv",
            mime="text/csv"
        )