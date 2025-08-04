import pandas as pd
import streamlit as st
import io
from sklearn.impute import KNNImputer

class MissingValueHandler:
    def __init__(self, df):
        self.df = df

    def handle_missing_values(self, numerical_strategy='mean', categorical_strategy='mode', drop_threshold=None):
        # Drop rows/columns based on threshold
        if drop_threshold is not None:
            self.df = self._drop_missing_values(drop_threshold)

        # Handle numerical columns
        self._handle_numerical_columns(numerical_strategy)

        # Handle categorical columns
        self._handle_categorical_columns(categorical_strategy)

        return self.df

    def _drop_missing_values(self, threshold):
        self.df = self.df.dropna(axis=1, thresh=int((1 - threshold) * len(self.df)))
        self.df = self.df.dropna(axis=0, thresh=int((1 - threshold) * len(self.df.columns)))
        return self.df

    def _handle_numerical_columns(self, strategy):
        numerical_columns = self.df.select_dtypes(include=['int64', 'float64']).columns

        if strategy == 'knn':
            imputer = KNNImputer(n_neighbors=3)
            self.df[numerical_columns] = imputer.fit_transform(self.df[numerical_columns])
        elif strategy == 'mean':
            for column in numerical_columns:
                self.df[column].fillna(self.df[column].mean(), inplace=True)
        elif strategy == 'median':
            for column in numerical_columns:
                self.df[column].fillna(self.df[column].median(), inplace=True)
        elif strategy == 'ffill':
            self.df[numerical_columns] = self.df[numerical_columns].ffill()
        elif strategy == 'bfill':
            self.df[numerical_columns] = self.df[numerical_columns].bfill()
        elif strategy == 'interpolate':
            self.df[numerical_columns] = self.df[numerical_columns].interpolate()
        elif strategy == 'drop':
            self.df.dropna(subset=numerical_columns, inplace=True)

    def _handle_categorical_columns(self, strategy):
        categorical_columns = self.df.select_dtypes(include=['object', 'category']).columns

        for column in categorical_columns:
            if strategy == 'mode':
                self.df[column].fillna(self.df[column].mode()[0], inplace=True)
            elif strategy == 'ffill':
                self.df[column] = self.df[column].ffill()
            elif strategy == 'bfill':
                self.df[column] = self.df[column].bfill()
            elif strategy == 'drop':
                self.df.dropna(subset=[column], inplace=True)

    def get_missing_value_count(self):
        return self.df.isnull().sum().sum()

# ================== STREAMLIT APP ==================

st.title("Imputation of misisng values")

uploaded_file = st.file_uploader("📂 Upload a CSV file", type=['csv'])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("### 🔍 Preview of Uploaded Data:")
    st.dataframe(df.head())

    missing_count = df.isnull().sum().sum()
    st.write(f"⚠️ **Total Missing Values:** {missing_count}")

    num_strategy = st.selectbox("📊 Numerical Strategy", [
        "mean", "median", "mode", "ffill", "bfill", "interpolate", "knn", "drop"
    ])

    cat_strategy = st.selectbox("🔠 Categorical Strategy", [
        "mode", "ffill", "bfill", "drop"
    ])

    drop_thresh = st.slider("📉 Drop Threshold (0 to 1)", 0.0, 1.0, 0.5)

    if st.button("✅ Clean Missing Values"):
        handler = MissingValueHandler(df)
        cleaned_df = handler.handle_missing_values(num_strategy, cat_strategy, drop_thresh)

        st.write("### ✅ Cleaned Data Preview:")
        st.dataframe(cleaned_df.head())

        # Show updated missing value count
        new_missing = handler.get_missing_value_count()
        st.success(f"✅ All missing values handled. Remaining missing: {new_missing}")

        buffer = io.BytesIO()
        cleaned_df.to_csv(buffer, index=False)
        buffer.seek(0)

        st.download_button(
            label="📥 Download Cleaned CSV",
            data=buffer,
            file_name="cleaned_data.csv",
            mime="text/csv"
        )
