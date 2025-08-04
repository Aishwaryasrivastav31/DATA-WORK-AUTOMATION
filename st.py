import pandas as pd
import streamlit as st
import io
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

class FeatureScaler:
    def __init__(self, df):
        self.df = df

    def scale_features(self, method):
        """Applies feature scaling using the chosen method."""
        scaler = None
        if method == "Standard Scaling (Z-Score)":
            scaler = StandardScaler()
        elif method == "Min-Max Scaling":
            scaler = MinMaxScaler()
        elif method == "Robust Scaling":
            scaler = RobustScaler()

        numeric_columns = self.df.select_dtypes(include=['int64', 'float64']).columns
        self.df[numeric_columns] = scaler.fit_transform(self.df[numeric_columns])
        return self.df

st.title("📊 Feature Scaling")

uploaded_file = st.file_uploader("📂 Upload a CSV file", type=['csv'])
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("### 🔍 Data Preview:")
    st.dataframe(df.head())

    method = st.selectbox("⚙️ Select Scaling Method:", 
                          ["Standard Scaling (Z-Score)", "Min-Max Scaling", "Robust Scaling"])

    if st.button("🚀 Apply Scaling"):
        scaler = FeatureScaler(df.copy())
        scaled_df = scaler.scale_features(method)

        st.write("### ✅ Scaled Data:")
        st.dataframe(scaled_df.head())

        # Download Button
        buffer = io.BytesIO()
        scaled_df.to_csv(buffer, index=False)
        buffer.seek(0)
        st.download_button("📥 Download Scaled Data", buffer, "scaled_data.csv", "text/csv")
