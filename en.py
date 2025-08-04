import pandas as pd
import streamlit as st
import io
from sklearn.preprocessing import LabelEncoder

class CategoricalEncoder:
    def __init__(self, df):
        self.df = df

    def apply_label_encoding(self, column):
       
        le = LabelEncoder()
        self.df[column] = le.fit_transform(self.df[column])
        return self.df

    def apply_one_hot_encoding(self, column):
        """Applies one-hot encoding to the selected column."""
        self.df = pd.get_dummies(self.df, columns=[column], drop_first=True, dtype=int)
        return self.df

    def apply_frequency_encoding(self, column):
        """Applies frequency encoding to the selected column."""
        freq_encoding = self.df[column].value_counts().to_dict()
        self.df[column] = self.df[column].map(freq_encoding)
        return self.df

st.title("📊 Categorical Encoding")

uploaded_file = st.file_uploader("📂 Upload a CSV file", type=['csv'])
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("### 🔍 Data Preview:")
    st.dataframe(df.head())
  
    all_columns = df.columns.tolist()
    selected_column = st.selectbox("🛠 Select Column for Encoding:", all_columns)
    encoding_method = st.selectbox("⚙️ Select Encoding Method:", ["Label Encoding", "One-Hot Encoding", "Frequency Encoding"])

    if st.button("🚀 Apply Encoding"):
        encoder = CategoricalEncoder(df.copy())
        
        if encoding_method == "Label Encoding":
            encoded_df = encoder.apply_label_encoding(selected_column)
        elif encoding_method == "One-Hot Encoding":
            encoded_df = encoder.apply_one_hot_encoding(selected_column)
        else:
            encoded_df = encoder.apply_frequency_encoding(selected_column)

        st.write("### ✅ Encoded Data:")
        st.dataframe(encoded_df.head())
        buffer = io.BytesIO()
        encoded_df.to_csv(buffer, index=False)
        buffer.seek(0)
        st.download_button("📥 Download Encoded Data", buffer, "encoded_data.csv", "text/csv")