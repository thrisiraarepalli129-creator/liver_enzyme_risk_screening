import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

st.set_page_config(
    page_title="Liver Screening Explorer",
    layout="wide"
)

st.title("Liver Enzyme Screening Explorer")

st.write(
    "An educational project for exploring liver biomarkers "
    "and comparing machine learning models."
)

uploaded_file = st.file_uploader(
    "Upload your liver dataset",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:

    try:
        if uploaded_file.name.lower().endswith(".csv"):
            df = pd.read_csv(
                uploaded_file,
                header=None,
                encoding="latin1"
            )
        else:
            df = pd.read_excel(
                uploaded_file,
                header=None
            )

        columns = [
            "Age",
            "Gender",
            "Total_Bilirubin",
            "Direct_Bilirubin",
            "Alkaline_Phosphotase",
            "Alamine_Aminotransferase",
            "Aspartate_Aminotransferase",
            "Total_Proteins",
            "Albumin",
            "Albumin_and_Globulin_Ratio"
        ]

        if df.shape[1] == 11:
            columns.append("Dataset")

        if df.shape[1] not in [10, 11]:

            st.error(
                f"Expected 10 or 11 columns, but found {df.shape[1]}."
            )

        else:
            df.columns = columns

            st.success("Dataset uploaded successfully!")

            st.subheader("Dataset Information")

            col1, col2 = st.columns(2)
            col1.metric("Total Rows", df.shape[0])
            col2.metric("Total Columns", df.shape[1])

            st.subheader("Dataset Preview")
            st.dataframe(df.head(10))

            st.subheader("Column Names")
            st.write(df.columns.tolist())

            cleaned_df = df.copy()

            numerical_columns = [
                "Age",
                "Total_Bilirubin",
                "Direct_Bilirubin",
                "Alkaline_Phosphotase",
                "Alamine_Aminotransferase",
                "Aspartate_Aminotransferase",
                "Total_Proteins",
                "Albumin",
                "Albumin_and_Globulin_Ratio"
            ]

            for column in numerical_columns:
                cleaned_df[column] = pd.to_numeric(
                    cleaned_df[column],
                    errors="coerce"
                )

            cleaned_df["Gender"] = (
                cleaned_df["Gender"]
                .astype("string")
                .str.strip()
                .str.title()
            )

            if "Dataset" in cleaned_df.columns:
                cleaned_df["Dataset"] = pd.to_numeric(
                    cleaned_df["Dataset"],
                    errors="coerce"
                )

            st.subheader("Missing Values Before Cleaning")
            st.write(cleaned_df.isnull().sum())

            for column in numerical_columns:
                median_value = cleaned_df[column].median()

                if pd.notna(median_value):
                    cleaned_df[column] = (
                        cleaned_df[column].fillna(median_value)
                    )

            gender_mode = cleaned_df["Gender"].mode()

            if not gender_mode.empty:
                cleaned_df["Gender"] = (
                    cleaned_df["Gender"].fillna(gender_mode[0])
                )

            st.subheader("Cleaned Dataset")

            st.write("Original rows:", df.shape[0])
            st.write("Rows after cleaning:", cleaned_df.shape[0])

            st.dataframe(cleaned_df.head(10))

            st.subheader("Missing Values After Cleaning")
            st.write(cleaned_df.isnull().sum())

            st.subheader("Dataset Statistics")
            st.write(cleaned_df[numerical_columns].describe())

            st.subheader("Gender Distribution")
            st.write(cleaned_df["Gender"].value_counts())

            st.subheader("Duplicate Records")

            st.write(
                "Number of duplicate rows:",
                cleaned_df.duplicated().sum()
            )

            if "Dataset" in cleaned_df.columns:
                st.subheader("Target Column Inspection")
                st.write(
                    cleaned_df["Dataset"].value_counts(dropna=False)
                )

            st.subheader("Biomarker Distributions")

            graph_columns = [
                ("Total_Bilirubin", "Total Bilirubin"),
                ("Direct_Bilirubin", "Direct Bilirubin"),
                ("Alkaline_Phosphotase", "Alkaline Phosphatase"),
                ("Total_Proteins", "Total Proteins"),
                ("Albumin", "Albumin"),
                ("Albumin_and_Globulin_Ratio", "Albumin and Globulin Ratio")
            ]

            for column, graph_title in graph_columns:

                st.subheader(graph_title + " Distribution")

                fig, ax = plt.subplots()

                values = cleaned_df[column].dropna()

                ax.hist(
                    values,
                    bins=20,
                    edgecolor="black"
                )

                ax.set_xlabel(graph_title)
                ax.set_ylabel("Number of Records")
                ax.set_title(graph_title + " Distribution")

                st.pyplot(fig)
                plt.close(fig)

            st.success("Data processing completed!")

            st.subheader("Final Processed Dataset")
            st.dataframe(cleaned_df)

            st.subheader("Machine Learning Models")

            if "Dataset" in cleaned_df.columns:

                ml_df = cleaned_df.copy()

                ml_df["Dataset"] = pd.to_numeric(
                    ml_df["Dataset"],
                    errors="coerce"
                )

                ml_df = ml_df.dropna(subset=["Dataset"])

                ml_df = ml_df[
                    ml_df["Dataset"].isin([1, 2])
                ].copy()

                X = ml_df.drop(columns=["Dataset"])
                y = ml_df["Dataset"]

                X = pd.get_dummies(
                    X,
                    columns=["Gender"],
                    drop_first=True
                )

                X = X.apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                if y.nunique() == 2 and y.value_counts().min() >= 2:

                    X_train, X_test, y_train, y_test = train_test_split(
                        X,
                        y,
                        test_size=0.2,
                        random_state=42,
                        stratify=y
                    )

                    models = {
                        "Naive Bayes": GaussianNB(),
                        "Logistic Regression": LogisticRegression(
                            max_iter=1000
                        )
                    }

                    results = []

                    for model_name, model in models.items():

                        pipeline = Pipeline([
                            (
                                "imputer",
                                SimpleImputer(strategy="median")
                            ),
                            (
                                "scaler",
                                StandardScaler()
                            ),
                            (
                                "model",
                                model
                            )
                        ])

                        pipeline.fit(X_train, y_train)
                        os.makedirs("models", exist_ok=True)

                        if model_name == "Naive Bayes":
                          joblib.dump(pipeline, "models/naive_bayes.pkl")
                        else:
                          joblib.dump(pipeline, "models/logistic_regression.pkl")

                        predictions = pipeline.predict(X_test)

                        accuracy = accuracy_score(
                            y_test,
                            predictions
                        )

                        report = classification_report(
                            y_test,
                            predictions,
                            zero_division=0,
                            output_dict=True
                        )

                        precision = report["weighted avg"]["precision"]
                        recall = report["weighted avg"]["recall"]
                        f1 = report["weighted avg"]["f1-score"]

                        results.append({
                            "Model": model_name,
                            "Accuracy": round(accuracy * 100, 2),
                            "Precision": round(precision * 100, 2),
                            "Recall": round(recall * 100, 2),
                            "F1 Score": round(f1 * 100, 2)
                        })

                        st.subheader(model_name)

                        st.metric(
                            "Accuracy",
                            f"{accuracy * 100:.2f}%"
                        )

                        st.write("Classification Report")

                        report_df = pd.DataFrame(report).transpose()

                        st.dataframe(
                            report_df,
                            use_container_width=True
                        )

                        st.write("Confusion Matrix")

                        fig, ax = plt.subplots()

                        ConfusionMatrixDisplay.from_predictions(
                            y_test,
                            predictions,
                            labels=[1, 2],
                            display_labels=[
                                "Class 1",
                                "Class 2"
                            ],
                            ax=ax,
                            cmap="Blues"
                        )

                        ax.set_title(
                            model_name + " Confusion Matrix"
                        )

                        st.pyplot(fig)
                        plt.close(fig)

                    st.subheader("Final Model Comparison")

                    results_df = pd.DataFrame(results)

                    st.dataframe(
                        results_df,
                        use_container_width=True
                    )

                    st.write("Performance Comparison")

                    st.bar_chart(
                        results_df.set_index("Model")
                    )

                else:
                    st.warning(
                        "The target column must contain both classes "
                        "1 and 2, with at least two records in each class."
                    )

            else:
                st.info(
                    "This 10-column dataset has no target column. "
                    "Upload the labelled 11-column dataset to train "
                    "the machine learning models."
                )

            st.info(
                "Educational demonstration only. "
                "Model outputs are not medical diagnoses."
            )

    except Exception as e:
        st.error(f"Unable to read dataset: {e}")

else:
    st.info("Please upload your liver dataset to begin.")