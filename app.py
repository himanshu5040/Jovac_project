
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import hashlib

from sdv.metadata import Metadata
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Synthetic Data Generator",
    page_icon="📊",
    layout="wide"
)

st.title("Synthetic Tabular Data Generator")
st.write(
    "Generate realistic synthetic tabular data using CTGAN and TVAE models."
)


# ---------------- FILE UPLOAD ----------------

uploaded_file = st.file_uploader(
    "Upload your CSV dataset",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        file_bytes = uploaded_file.getvalue()
        file_hash = hashlib.md5(file_bytes).hexdigest()

        df = pd.read_csv(uploaded_file)

        if df.empty:
            st.error("The uploaded dataset is empty.")
            st.stop()

        if len(df.columns) < 1:
            st.error("Dataset has no columns.")
            st.stop()

        # Clear old generated data when a new file is uploaded
        if st.session_state.get("file_hash") != file_hash:
            st.session_state["file_hash"] = file_hash
            st.session_state.pop("synthetic_data", None)

        st.success("Dataset uploaded successfully!")

        # ---------------- DATA OVERVIEW ----------------

        st.header("1. Dataset Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Rows", df.shape[0])
        col2.metric("Total Columns", df.shape[1])
        col3.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        # ---------------- DATA ANALYSIS ----------------

        st.header("2. Dataset Analysis")

        st.subheader("Column Information")

        info_df = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values,
            "Unique Values": df.nunique().values
        })

        st.dataframe(info_df, use_container_width=True)

        st.subheader("Statistical Summary")
        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True
        )

        st.subheader("Missing Values Analysis")

        missing_df = df.isnull().sum().reset_index()
        missing_df.columns = ["Column", "Missing Values"]

        st.bar_chart(
            missing_df.set_index("Column")
        )

        # ---------------- DATA PREPARATION ----------------

        st.header("3. Synthetic Data Generation")

        st.write(
            "Select a model and configure the number of rows "
            "and training epochs."
        )

        model_name = st.selectbox(
            "Select Model",
            ["CTGAN", "TVAE"]
        )

        number_of_rows = st.number_input(
            "Number of Synthetic Rows",
            min_value=10,
            max_value=100000,
            value=1000,
            step=100
        )

        epochs = st.slider(
            "Training Epochs",
            min_value=10,
            max_value=500,
            value=100,
            step=10
        )

        if st.button("Train Model and Generate Data"):

            try:
                with st.spinner("Preparing dataset and training model..."):

                    training_df = df.copy()

                    # Remove completely empty columns
                    empty_columns = training_df.columns[
                        training_df.isnull().all()
                    ]

                    training_df = training_df.drop(
                        columns=empty_columns
                    )

                    if training_df.empty:
                        st.error("No usable columns found.")
                        st.stop()

                    # Fill missing values
                    for column in training_df.columns:

                        if training_df[column].dtype == "object":
                            training_df[column] = (
                                training_df[column].fillna("Unknown")
                            )

                        else:
                            median_value = training_df[column].median()

                            if pd.isna(median_value):
                                training_df[column] = (
                                    training_df[column].fillna(0)
                                )
                            else:
                                training_df[column] = (
                                    training_df[column].fillna(median_value)
                                )

                    # Create metadata
                    metadata = Metadata.detect_from_dataframe(training_df)

                    # Select model
                    if model_name == "CTGAN":

                        synthesizer = CTGANSynthesizer(
                            metadata,
                            epochs=epochs,
                            verbose=False
                        )

                    else:

                        synthesizer = TVAESynthesizer(
                            metadata,
                            epochs=epochs,
                            verbose=False
                        )

                    # Train model
                    synthesizer.fit(training_df)

                    # Generate synthetic dataset
                    synthetic_df = synthesizer.sample(
                        num_rows=int(number_of_rows)
                    )

                    st.session_state["synthetic_data"] = synthetic_df

                st.success(
                    f"{model_name} model trained successfully!"
                )

            except Exception as error:
                st.error(f"Generation Error: {error}")

        # ---------------- GENERATED DATA ----------------

        if "synthetic_data" in st.session_state:

            synthetic_df = st.session_state["synthetic_data"]

            st.header("4. Generated Synthetic Dataset")

            st.metric(
                "Generated Rows",
                len(synthetic_df)
            )

            st.dataframe(
                synthetic_df.head(20),
                use_container_width=True
            )

            # ---------------- COMPARISON ----------------

            st.header("5. Real vs Synthetic Comparison")

            common_columns = [
                col for col in df.columns
                if col in synthetic_df.columns
            ]

            selected_column = st.selectbox(
                "Select Column for Comparison",
                common_columns
            )

            fig, ax = plt.subplots(figsize=(9, 4))

            if (
                pd.api.types.is_numeric_dtype(df[selected_column])
                and pd.api.types.is_numeric_dtype(
                    synthetic_df[selected_column]
                )
            ):

                ax.hist(
                    df[selected_column].dropna(),
                    bins=30,
                    alpha=0.5,
                    label="Real Data"
                )

                ax.hist(
                    synthetic_df[selected_column].dropna(),
                    bins=30,
                    alpha=0.5,
                    label="Synthetic Data"
                )

                ax.set_xlabel(selected_column)
                ax.set_ylabel("Frequency")
                ax.legend()

            else:

                real_counts = (
                    df[selected_column]
                    .astype(str)
                    .value_counts()
                    .head(10)
                )

                synthetic_counts = (
                    synthetic_df[selected_column]
                    .astype(str)
                    .value_counts()
                    .head(10)
                )

                comparison = pd.DataFrame({
                    "Real Data": real_counts,
                    "Synthetic Data": synthetic_counts
                }).fillna(0)

                comparison.plot(
                    kind="bar",
                    ax=ax
                )

                ax.set_ylabel("Count")
                ax.legend()

            st.pyplot(fig)
            plt.close(fig)

            # ---------------- DOWNLOAD ----------------

            st.header("6. Download Synthetic Data")

            csv_data = synthetic_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Synthetic CSV",
                data=csv_data,
                file_name="synthetic_data.csv",
                mime="text/csv"
            )

    except Exception as error:
        st.error(f"Dataset Error: {error}")

else:

    st.info("Please upload a CSV file to get started.")

    st.subheader("Project Features")

    st.write("- CSV Dataset Upload")
    st.write("- Dataset Analysis")
    st.write("- Missing Value Analysis")
    st.write("- CTGAN Model")
    st.write("- TVAE Model")
    st.write("- Synthetic Data Generation")
    st.write("- Real vs Synthetic Comparison")
    st.write("- CSV Download")
