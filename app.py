
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sdv.metadata import Metadata
from sdmetrics.reports import QualityReport
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Synthetic Data Generator",
    page_icon="📊",
    layout="wide"
)

st.title("Synthetic Tabular Data Generator")
st.write(
    "Generate realistic synthetic tabular data "
    "using CTGAN and TVAE models."
)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def prepare_training_data(data):

    df = data.copy()

    # Clean column names
    df.columns = [
        str(col).strip() if str(col).strip() else f"column_{i}"
        for i, col in enumerate(df.columns)
    ]

    # Remove duplicate columns
    df = df.loc[:, ~df.columns.duplicated()]

    # Remove completely empty rows and columns
    df = df.dropna(axis=0, how="all")
    df = df.dropna(axis=1, how="all")

    if df.empty:
        raise ValueError("Dataset has no usable data.")

    # Handle infinite values
    df = df.replace([np.inf, -np.inf], np.nan)

    # Handle missing values
    for column in df.columns:

        if pd.api.types.is_numeric_dtype(df[column]):

            median_value = df[column].median()

            if pd.isna(median_value):
                df[column] = df[column].fillna(0)
            else:
                df[column] = df[column].fillna(median_value)

        else:

            mode_values = df[column].mode(dropna=True)

            if not mode_values.empty:
                fill_value = mode_values.iloc[0]
            else:
                fill_value = "Missing"

            df[column] = df[column].fillna(fill_value)

    # Convert categorical columns to object
    for column in df.columns:

        if isinstance(df[column].dtype, pd.CategoricalDtype):
            df[column] = df[column].astype(str)

    return df


def create_synthesizer(model_name, metadata, epochs):

    if model_name == "CTGAN":

        return CTGANSynthesizer(
            metadata,
            epochs=epochs,
            verbose=False
        )

    return TVAESynthesizer(
        metadata,
        epochs=epochs,
        verbose=False
    )


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "real_data" not in st.session_state:
    st.session_state.real_data = None

if "synthetic_data" not in st.session_state:
    st.session_state.synthetic_data = None

if "selected_model" not in st.session_state:
    st.session_state.selected_model = None


# --------------------------------------------------
# 1. DATASET UPLOAD
# --------------------------------------------------

st.header("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        uploaded_data = pd.read_csv(uploaded_file)

        if uploaded_data.empty:
            st.error("Uploaded CSV file is empty.")

        else:

            st.session_state.real_data = uploaded_data
            st.session_state.synthetic_data = None

            st.success("Dataset uploaded successfully!")

    except Exception as error:

        st.error(f"CSV Upload Error: {error}")


# --------------------------------------------------
# 2. DATASET ANALYSIS
# --------------------------------------------------

if st.session_state.real_data is not None:

    data = st.session_state.real_data

    st.header("2. Dataset Analysis")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Rows", data.shape[0])
    col2.metric("Total Columns", data.shape[1])
    col3.metric("Missing Values", int(data.isnull().sum().sum()))
    col4.metric("Duplicate Rows", int(data.duplicated().sum()))

    st.subheader("Dataset Preview")

    st.dataframe(
        data.head(10),
        use_container_width=True
    )

    st.subheader("Column Data Types")

    dtype_df = pd.DataFrame({
        "Column": data.columns,
        "Data Type": data.dtypes.astype(str).values,
        "Missing Values": data.isnull().sum().values
    })

    st.dataframe(
        dtype_df,
        use_container_width=True
    )

    st.subheader("Statistical Summary")

    st.dataframe(
        data.describe(include="all").T,
        use_container_width=True
    )

    st.subheader("Missing Values Analysis")

    missing_data = data.isnull().sum()

    missing_data = missing_data[missing_data > 0]

    if not missing_data.empty:

        st.bar_chart(missing_data)

    else:

        st.success("No missing values found.")


    # --------------------------------------------------
    # 3. SYNTHETIC DATA GENERATION
    # --------------------------------------------------

    st.header("3. Synthetic Data Generation")

    st.write(
        "Select a model and configure the number "
        "of synthetic rows and training epochs."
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
        max_value=300,
        value=80,
        step=10
    )

    if st.button(
        "Train Model and Generate Data",
        type="primary"
    ):

        try:

            with st.spinner(
                "Preparing dataset and detecting metadata..."
            ):

                training_df = prepare_training_data(data)

                # SDV 2.2.0 metadata detection.
                # One table is supplied as a dictionary.

                metadata = Metadata.detect_from_dataframes(
                    {"adult": training_df}
                )

            with st.spinner(
                f"Training {model_name} model..."
            ):

                synthesizer = create_synthesizer(
                    model_name,
                    metadata,
                    epochs
                )

                # Fit using the one-table dictionary
                synthesizer.fit(
                    {"adult": training_df}
                )

            with st.spinner("Generating synthetic data..."):

                synthetic_data = synthesizer.sample(
                    num_rows=int(number_of_rows)
                )

                # Handle dictionary output if returned
                if isinstance(synthetic_data, dict):
                    synthetic_data = synthetic_data["adult"]

                if not isinstance(synthetic_data, pd.DataFrame):
                    raise TypeError(
                        "Model did not return a pandas DataFrame."
                    )

            st.session_state.synthetic_data = synthetic_data
            st.session_state.selected_model = model_name

            st.success(
                f"{model_name} training and data generation completed!"
            )

        except Exception as error:

            st.error(f"Generation Error: {error}")
            st.exception(error)


# --------------------------------------------------
# 4. GENERATED DATA
# --------------------------------------------------

if st.session_state.synthetic_data is not None:

    synthetic_data = st.session_state.synthetic_data

    st.header("4. Generated Synthetic Data")

    st.success(
        f"Generated {len(synthetic_data)} synthetic rows "
        f"using {st.session_state.selected_model}."
    )

    st.subheader("Synthetic Data Preview")

    st.dataframe(
        synthetic_data.head(10),
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Synthetic Rows",
        synthetic_data.shape[0]
    )

    col2.metric(
        "Synthetic Columns",
        synthetic_data.shape[1]
    )

    # CSV download
    csv_data = synthetic_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Synthetic CSV",
        data=csv_data,
        file_name="synthetic_data.csv",
        mime="text/csv"
    )


    # --------------------------------------------------
    # 5. REAL VS SYNTHETIC COMPARISON
    # --------------------------------------------------

    st.header("5. Real vs Synthetic Data Comparison")

    real_data = st.session_state.real_data

    common_columns = [
        col for col in real_data.columns
        if col in synthetic_data.columns
    ]

    if common_columns:

        selected_column = st.selectbox(
            "Select Column for Comparison",
            common_columns
        )

        st.subheader(
            f"Comparison: {selected_column}"
        )

        fig, ax = plt.subplots(figsize=(9, 4))

        if (
            pd.api.types.is_numeric_dtype(real_data[selected_column])
            and
            pd.api.types.is_numeric_dtype(
                synthetic_data[selected_column]
            )
        ):

            ax.hist(
                pd.to_numeric(
                    real_data[selected_column],
                    errors="coerce"
                ).dropna(),
                bins=30,
                alpha=0.6,
                label="Real Data"
            )

            ax.hist(
                pd.to_numeric(
                    synthetic_data[selected_column],
                    errors="coerce"
                ).dropna(),
                bins=30,
                alpha=0.6,
                label="Synthetic Data"
            )

            ax.set_xlabel(selected_column)
            ax.set_ylabel("Frequency")

        else:

            real_counts = (
                real_data[selected_column]
                .astype(str)
                .value_counts()
                .head(10)
            )

            synthetic_counts = (
                synthetic_data[selected_column]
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
        plt.xticks(rotation=45)
        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

    else:

        st.warning(
            "No common columns available for comparison."
        )


# --------------------------------------------------
# EMPTY STATE
# --------------------------------------------------

else:

    st.info(
        "Please upload a CSV file to get started."
    )

# --------------------------------------------------
# 6. DATA QUALITY EVALUATION
# --------------------------------------------------

if (
    st.session_state.real_data is not None
    and st.session_state.synthetic_data is not None
):

    st.header("6. Data Quality Evaluation")

    real_df = st.session_state.real_data
    synthetic_df = st.session_state.synthetic_data

    # Missing values
    real_missing = int(real_df.isnull().sum().sum())
    synthetic_missing = int(synthetic_df.isnull().sum().sum())

    # Duplicate rows
    real_duplicates = int(real_df.duplicated().sum())
    synthetic_duplicates = int(synthetic_df.duplicated().sum())

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Real Data")
        st.metric("Missing Values", real_missing)
        st.metric("Duplicate Rows", real_duplicates)

    with col2:
        st.subheader("Synthetic Data")
        st.metric("Missing Values", synthetic_missing)
        st.metric("Duplicate Rows", synthetic_duplicates)

    # Numeric statistical comparison
    numeric_columns = [
        col for col in real_df.columns
        if col in synthetic_df.columns
        and pd.api.types.is_numeric_dtype(real_df[col])
        and pd.api.types.is_numeric_dtype(synthetic_df[col])
    ]

    if numeric_columns:

        st.subheader("Numerical Distribution Comparison")

        comparison_rows = []

        for column in numeric_columns:

            real_mean = pd.to_numeric(
                real_df[column], errors="coerce"
            ).mean()

            synthetic_mean = pd.to_numeric(
                synthetic_df[column], errors="coerce"
            ).mean()

            comparison_rows.append({
                "Column": column,
                "Real Mean": real_mean,
                "Synthetic Mean": synthetic_mean,
                "Mean Difference": abs(
                    real_mean - synthetic_mean
                ) if pd.notna(real_mean) and pd.notna(synthetic_mean) else np.nan
            })

        quality_df = pd.DataFrame(comparison_rows)

        st.dataframe(quality_df, use_container_width=True)

    else:
        st.info("No common numeric columns available.")


# --------------------------------------------------
# 7. ADVANCED SDMETRICS QUALITY REPORT
# --------------------------------------------------

if (
    st.session_state.real_data is not None
    and st.session_state.synthetic_data is not None
):

    st.header("7. Advanced SDMetrics Quality Report")

    st.write(
        "Evaluate synthetic data quality using "
        "official SDMetrics statistical metrics."
    )

    if st.button("Generate Advanced Quality Report"):

        try:
            with st.spinner("Preparing metadata and evaluating quality..."):

                real_df = prepare_training_data(
                    st.session_state.real_data
                )

                synthetic_df = st.session_state.synthetic_data.copy()

                # Detect metadata
                metadata_obj = Metadata.detect_from_dataframes(
                    {"adult": real_df}
                )

                # Extract single-table metadata
                metadata_dict = metadata_obj.to_dict()
                table_metadata = metadata_dict["tables"]["adult"]

                # Generate actual SDMetrics report
                report = QualityReport()

                report.generate(
                    real_data=real_df,
                    synthetic_data=synthetic_df,
                    metadata=table_metadata,
                    verbose=False
                )

            # Overall quality score
            overall_score = report.get_score()

            st.success("Advanced Quality Report generated!")

            st.metric(
                "Overall Quality Score",
                f"{overall_score * 100:.2f}%"
            )

            # Individual property scores
            shapes_details = report.get_details("Column Shapes")
            trends_details = report.get_details("Column Pair Trends")

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Column Shapes")
                st.dataframe(
                    shapes_details,
                    use_container_width=True
                )

            with col2:
                st.subheader("Column Pair Trends")
                st.dataframe(
                    trends_details,
                    use_container_width=True
                )

            # Visualizations
            st.subheader("Quality Visualizations")

            shapes_plot = report.get_visualization(
                "Column Shapes"
            )

            trends_plot = report.get_visualization(
                "Column Pair Trends"
            )

            st.plotly_chart(
                shapes_plot,
                use_container_width=True
            )

            st.plotly_chart(
                trends_plot,
                use_container_width=True
            )

        except Exception as error:
            st.error(f"Quality Report Error: {error}")
            st.exception(error)

