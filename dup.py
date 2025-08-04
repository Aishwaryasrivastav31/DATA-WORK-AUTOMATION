import pandas as pd
import streamlit as st
import io

class DuplicateValueHandler:
    def __init__(self, df):
        self.df = df

    def get_duplicate_count(self):
        """Returns the total count of duplicate rows in the dataset."""
        return self.df.duplicated().sum()

    def drop_duplicates(self, keep='first'):
        """
        Drop duplicate values from the dataset.

        Parameters:
        - keep: 'first' (keep first occurrence), 'last' (keep last occurrence), or False (drop all)

        Returns:
        - DataFrame without duplicate values.
        """
        self.df = self.df.drop_duplicates(keep=keep)
        return self.df

# ================== STREAMLIT INTEGRATION ==================

st.title("🗑️ Duplicate Value Handler")

# File Upload Section
uploaded_file = st.file_uploader("📂 Upload a CSV file", type=['csv'])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    
    st.write("### 🔍 Preview of Uploaded Data:")
    st.dataframe(df.head())

    # Display Duplicate Values Count
    duplicate_count = df.duplicated().sum()
    st.write(f"⚠️ **Total Duplicate Rows:** {duplicate_count}")

    # User selects drop strategy
    drop_strategy = st.selectbox("📝 Keep Which Duplicates?", ["first", "last", "drop all"])

    if st.button("✅ Remove Duplicates"):
        handler = DuplicateValueHandler(df)
        cleaned_df = handler.drop_duplicates(keep=drop_strategy if drop_strategy != "drop all" else False)

        st.write("### ✅ Cleaned Data Preview:")
        st.dataframe(cleaned_df.head())

        # Download Button for Cleaned Data
        buffer = io.BytesIO()
        cleaned_df.to_csv(buffer, index=False)
        buffer.seek(0)

        st.download_button(
            label="📥 Download Cleaned CSV",
            data=buffer,
            file_name="cleaned_data_no_duplicates.csv",
            mime="text/csv"
        )
