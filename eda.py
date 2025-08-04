import streamlit as st
import pandas as pd
from pycaret.classification import *
import os
import tempfile
import io
import traceback
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.preprocessing import LabelEncoder
from scipy import stats

# Disable tqdm progress bars globally
os.environ["TQDM_DISABLE"] = "1"

# Streamlit app layout
st.set_page_config(page_title="Advanced Dataset Analyzer with AutoML", layout="wide")
st.title("📊 Advanced Dataset Analysis and Classification App")
st.write("Upload a CSV file or use the Titanic dataset to analyze the entire dataset and run a classification pipeline.")

# Upload section
uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
use_sample = st.checkbox("Or use sample Titanic dataset")

if uploaded_file or use_sample:
    try:
        if use_sample:
            df = sns.load_dataset("titanic")
        else:
            df = pd.read_csv(uploaded_file)
        st.success("✅ Data loaded successfully!")

        st.write("### 🧾 Dataset Preview")
        st.dataframe(df.head())
        st.write("### 📐 Dataset Info")
        st.write(f"**Shape:** {df.shape}")
        st.write(f"**Size:** {df.size}")
        st.write(f"**Dimensions:** {df.ndim}")
        st.dataframe(df.dtypes.astype(str))

        # Missing Values
        st.write("## 🔍 Missing Values")
        missing_df = df.isnull().sum()
        st.dataframe(missing_df[missing_df > 0])

        impute_method = st.selectbox("Select missing value imputation method:", [
            "None", "Mean", "Median", "Mode", "Forward Fill", "Backward Fill", "Interpolation", "KNN Imputer"])

        if impute_method != "None":
            if impute_method == "Mean":
                df.fillna(df.mean(numeric_only=True), inplace=True)
            elif impute_method == "Median":
                df.fillna(df.median(numeric_only=True), inplace=True)
            elif impute_method == "Mode":
                for col in df.columns:
                    df[col].fillna(df[col].mode()[0], inplace=True)
            elif impute_method == "Forward Fill":
                df.fillna(method='ffill', inplace=True)
            elif impute_method == "Backward Fill":
                df.fillna(method='bfill', inplace=True)
            elif impute_method == "Interpolation":
                df.interpolate(method='linear', inplace=True)
            elif impute_method == "KNN Imputer":
                num_df = df.select_dtypes(include=['float64', 'int64'])
                imputer = KNNImputer(n_neighbors=3)
                df[num_df.columns] = imputer.fit_transform(num_df)
            st.success(f"✅ Missing values handled using {impute_method}")
            st.dataframe(df.isnull().sum())

        # Encoding
        st.write("## 🔤 Encoding Categorical Features")
        encode_method = st.selectbox("Select encoding method:", ["None", "Label Encoding"])
        cat_cols = df.select_dtypes(include=["object", "category"]).columns
        if encode_method == "Label Encoding":
            le = LabelEncoder()
            for col in cat_cols:
                df[col] = df[col].astype(str)
                df[col] = le.fit_transform(df[col])
            st.success("✅ Label Encoding applied")

        # Outlier Detection and Handling
        st.write("## ⚠️ Outlier Detection")
        num_cols = df.select_dtypes(include=['float64', 'int64']).columns
        outlier_summary = {}
        for col in num_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            outliers = ((df[col] < lower) | (df[col] > upper)).sum()
            outlier_summary[col] = outliers
        st.dataframe(pd.DataFrame(outlier_summary.items(), columns=["Column", "Outlier Count"]))

        outlier_handle = st.selectbox("Select method to handle outliers:", ["None", "Cap using IQR", "Remove Outliers"])
        if outlier_handle != "None":
            for col in num_cols:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR
                if outlier_handle == "Cap using IQR":
                    df[col] = np.where(df[col] < lower, lower, np.where(df[col] > upper, upper, df[col]))
                elif outlier_handle == "Remove Outliers":
                    df = df[(df[col] >= lower) & (df[col] <= upper)]
            st.success(f"✅ Outliers handled using {outlier_handle}")

        # Color choice for plots
        plot_color = st.color_picker("Choose a color for your plots", "#69b3a2")

        # Full EDA
        if st.button("Run Full EDA"):
            with st.spinner("Running Full EDA..."):
                try:
                    st.write("### 📊 Exploratory Data Analysis of Entire Dataset")
                    # Descriptive Statistics
                    st.write("**Descriptive Statistics**")
                    st.write("Summary for numerical and categorical columns:")
                    st.dataframe(df.describe(include='all'))
                    # Missing Values
                    st.write("**Missing Values Heatmap**")
                    st.write(f"Total rows: {len(df)}")
                    missing_counts = df.isnull().sum()
                    st.write("Missing values per column:")
                    st.write(missing_counts[missing_counts > 0] if missing_counts.sum() > 0 else "No missing values.")
                    plt.figure(figsize=(10, 6))
                    sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
                    plt.title("Missing Values Heatmap")
                    st.pyplot(plt.gcf())
                    # Numerical Columns Histograms
                    for col in num_cols:
                        st.write(f"**Histogram for {col}**")
                        plt.figure(figsize=(10, 6))
                        sns.histplot(df[col].dropna(), kde=True, color=plot_color)
                        plt.title(f"Histogram: {col}")
                        st.pyplot(plt.gcf())
                    # Categorical Columns Bar Plots
                    for col in cat_cols:
                        st.write(f"**Bar Plot for {col}**")
                        plt.figure(figsize=(10, 6))
                        sns.countplot(y=df[col], order=df[col].value_counts().index, color=plot_color)
                        plt.title(f"Bar Plot: {col}")
                        st.pyplot(plt.gcf())
                    # Correlation Matrix
                    if len(num_cols) > 1:
                        st.write("**Correlation Matrix**")
                        corr = df[num_cols].corr()
                        plt.figure(figsize=(10, 8))
                        sns.heatmap(corr, annot=True, cmap='coolwarm')
                        plt.title("Correlation Matrix")
                        st.pyplot(plt.gcf())
                    else:
                        st.write("Not enough numerical columns to compute correlation matrix.")
                except Exception as e:
                    st.error(f"❌ Error running EDA: {e}\n{traceback.format_exc()}")

        # Pairplot
        st.write("## 🔗 Pairplot")
        try:
            fig = sns.pairplot(df[num_cols], plot_kws={'color': plot_color})
            st.pyplot(fig)
        except:
            st.warning("Pairplot couldn't be rendered")

        # Heatmap
        st.write("## 🔥 Heatmap of Correlations")
        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
            st.pyplot(fig)
        except:
            st.warning("Correlation heatmap couldn't be rendered")

        # Violin Plot
        st.write("## 🎻 Violin Plots")
        if len(cat_cols) > 0:
            group_col = st.selectbox("Select categorical column for violin plots", cat_cols)
            for col in num_cols:
                try:
                    fig, ax = plt.subplots(figsize=(8, 4))
                    sns.violinplot(x=df[group_col], y=df[col], color=plot_color, ax=ax)
                    ax.set_title(f"{col} distribution by {group_col}")
                    st.pyplot(fig)
                except:
                    st.warning(f"Violin plot for {col} by {group_col} couldn't be rendered")

        # Hypothesis Testing
        st.write("## 🔬 Hypothesis Testing")
        if len(num_cols) >= 2:
            col1 = st.selectbox("Select first numerical column", num_cols)
            col2 = st.selectbox("Select second numerical column", num_cols, index=1)
            try:
                t_stat, p_val = stats.ttest_ind(df[col1].dropna(), df[col2].dropna(), nan_policy='omit')
                st.write(f"T-statistic: {t_stat:.4f}, P-value: {p_val:.4f}")
                if p_val < 0.05:
                    st.success("✅ Statistically significant difference (p < 0.05)")
                else:
                    st.info("ℹ️ No statistically significant difference (p >= 0.05)")
            except:
                st.warning("Hypothesis test couldn't be performed")

        # Classification Pipeline
        st.write("### 🎯 Classification Pipeline")
        target_column = st.selectbox("Choose target column for classification", df.columns)
        st.write(f"### 🔎 Target Column: `{target_column}`")
        st.write(f"- **Data Type**: {df[target_column].dtype}")
        st.write(f"- **Number of Unique Values**: {df[target_column].nunique()}")

        # Class balance check
        st.write("### ⚖️ Class Balance Check")
        class_counts = df[target_column].value_counts(normalize=True)
        st.write("Class distribution (proportions):")
        st.write(class_counts.to_string())
        if class_counts.min() < 0.1:
            st.warning("⚠️ Classes are imbalanced. Consider balancing techniques.")

        # Handle numerical target columns
        if df[target_column].dtype in ['float64', 'float32', 'int64', 'int32'] and df[target_column].nunique() > 10:
            st.warning("⚠️ Numerical target with many unique values. Consider binning for classification.")
            if st.checkbox("📊 Bin numerical target into categories?"):
                num_bins = st.slider("Select number of bins", 2, 10, 3)
                try:
                    df[target_column + '_binned'] = pd.qcut(df[target_column], q=num_bins, labels=False, duplicates='drop')
                    st.write(f"Created binned column: `{target_column}_binned`")
                    target_column = target_column + '_binned'
                    st.write(f"- **Data Type**: {df[target_column].dtype}")
                    st.write(f"- **Number of Unique Values**: {df[target_column].nunique()}")
                except Exception as bin_error:
                    st.error(f"❌ Error binning target: {bin_error}\n{traceback.format_exc()}")

        # Validate target column
        if df[target_column].nunique() < 2:
            st.error(f"❌ Target column `{target_column}` has fewer than two unique values ({df[target_column].nunique()}). Select a column with at least two unique values.")
        elif df[target_column].dtype not in ['object', 'category', 'int64', 'int32', 'float64', 'float32']:
            st.error(f"❌ Target column `{target_column}` has unsuitable data type ({df[target_column].dtype}). Use categorical, integer, or float.")
        else:
            if st.button("Run Classification Pipeline with EDA"):
                with st.spinner("Running pipeline..."):
                    try:
                        # Clean data
                        st.write("### 🧹 Data Cleaning")
                        cleaned_data = df.dropna()
                        st.write(f"Removed {len(df) - len(cleaned_data)} rows with missing values.")

                        # Setup PyCaret
                        st.write("### 🔄 Data Transformation")
                        st.write("Applying preprocessing (encoding, scaling, etc.) via PyCaret...")
                        clf_setup = setup(
                            data=cleaned_data,
                            target=target_column,
                            preprocess=True,
                            normalize=True,
                            session_id=123,
                            use_gpu=False,
                            log_experiment=False,
                            html=False
                        )

                        # Train and evaluate models
                        st.write("### 🤖 Model Training")
                        best_model = compare_models(verbose=False)
                        final_model = finalize_model(best_model)
                        st.write("Generating predictions...")

                        # Generate predictions
                        predictions = predict_model(final_model)

                        # Display results
                        st.write("### 🏆 Best Model Summary")
                        st.write("This shows the best model’s performance metrics (e.g., accuracy, F1-score).")
                        st.write(best_model)

                        st.write("### 🔮 Predictions")
                        st.write("This table shows the predicted class for each row (e.g., 'survived' or 'not survived') and the prediction score (confidence level, 0 to 1, where higher means more certain).")
                        st.dataframe(predictions)

                        # Download predictions
                        csv = predictions.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download Predictions",
                            data=csv,
                            file_name='predictions.csv',
                            mime='text/csv'
                        )

                        # Model performance plots
                        st.write("### 📊 Model Performance Plots")
                        try:
                            st.write("**Confusion Matrix**: Shows correct vs. incorrect predictions.")
                            st.pyplot(plot_model(best_model, plot='confusion_matrix', save=True))
                            if best_model.__class__.__name__ in ['LogisticRegression', 'RandomForestClassifier', 'GradientBoostingClassifier', 'XGBClassifier', 'CatBoostClassifier', 'LGBMClassifier']:
                                st.write("**ROC Curve**: Measures model performance across thresholds.")
                                st.pyplot(plot_model(best_model, plot='auc', save=True))
                            st.write("**Feature Importance**: Shows which features matter most.")
                            st.pyplot(plot_model(best_model, plot='feature', save=True))
                        except Exception as e:
                            st.error(f"❌ Error plotting model: {e}\n{traceback.format_exc()}")

                        # Save model
                        try:
                            temp_dir = tempfile.gettempdir()
                            model_path = os.path.join(temp_dir, 'best_model')
                            st.write(f"Saving model to: {model_path}")
                            save_model(final_model, model_path)
                            st.success(f"✅ Model saved as `{os.path.basename(model_path)}.pkl`")
                            with open(f"{model_path}.pkl", 'rb') as f:
                                st.download_button(
                                    label="📥 Download Model",
                                    data=f,
                                    file_name='best_model.pkl',
                                    mime='application/octet-stream'
                                )
                        except Exception as save_error:
                            st.error(f"❌ Error saving model: {save_error}\n{traceback.format_exc()}")
                        finally:
                            model_file = f"{model_path}.pkl"
                            if os.path.exists(model_file):
                                try:
                                    os.remove(model_file)
                                    st.write(f"Cleaned up: {model_file}")
                                except Exception as cleanup_error:
                                    st.error(f"❌ Error cleaning up: {cleanup_error}\n{traceback.format_exc()}")

                    except Exception as pipeline_error:
                        st.error(f"❌ Pipeline error: {pipeline_error}\n{traceback.format_exc()}")

        st.success("✅ Complete Data Analysis and Classification Setup Done!")

    except Exception as e:
        st.error(f"❌ Error reading file: {e}\n{traceback.format_exc()}")