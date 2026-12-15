# 🚀 Synthetic Tabular Data Generator

> **AI-Based Generation of Privacy-Aware and Statistically Representative Synthetic Tabular Data**

An AI/ML-based application that generates synthetic tabular datasets using deep learning models while evaluating how closely the generated data represents the original dataset.

## 📖 About the Project

Real-world datasets may contain sensitive or personally identifiable information, which can create challenges when sharing data for research, testing, and machine learning applications.

The **Synthetic Tabular Data Generator** aims to address this challenge by learning statistical patterns and relationships from an input dataset and generating artificial data with similar characteristics.

The application provides an interactive dashboard where users can upload CSV datasets, preprocess data, train synthetic data generation models, evaluate generated data quality, visualize comparisons, and download synthetic datasets.

## 🎯 Objectives

- Generate realistic synthetic tabular datasets.
- Preserve statistical distributions and feature relationships.
- Reduce the need to share original sensitive datasets.
- Support machine learning research and experimentation.
- Evaluate synthetic data quality using statistical metrics.
- Provide an easy-to-use web dashboard.

## ✨ Key Features

### 1. Dataset Upload and Analysis
- Upload datasets in CSV format.
- View dataset dimensions and data preview.
- Identify missing values and duplicate records.
- Analyze column names and data types.
- View basic statistical information.

### 2. Data Preprocessing
- Handle missing values.
- Remove duplicate columns.
- Handle infinite values.
- Prepare categorical and numerical features.
- Prepare data for model training.

### 3. Synthetic Data Generation
Supports two synthetic data generation models:

- **CTGAN (Conditional Tabular GAN):** Generates synthetic tabular data using a conditional generative adversarial network.
- **TVAE (Tabular Variational Autoencoder):** Generates synthetic tabular data using a variational autoencoder architecture.

Users can select a model, configure training parameters, and generate synthetic records.

### 4. Synthetic Data Evaluation
- Compare original and synthetic datasets.
- Analyze missing and duplicate values.
- Compare numerical feature statistics.
- Generate an advanced SDMetrics Quality Report.
- Evaluate Column Shapes and Column Pair Trends.
- Display an overall quality score.

### 5. Data Visualization and Export
- Visualize original versus synthetic data.
- Display statistical comparison graphs.
- View generated synthetic records.
- Download generated datasets as CSV files.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Synthetic Data Generation | SDV, CTGAN, TVAE |
| Quality Evaluation | SDMetrics |
| Visualization | Matplotlib, Plotly |
| Dashboard | Streamlit |
| Version Control | Git, GitHub |

## 📂 Project Structure

```text
Jovac_project/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── dataset/
│   ├── adult.csv
│   └── adult_clean.csv
│
├── generated_data/
│   └── income_distribution.png
│
└── notebooks/
    └── data.ipynb
```

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/himanshu5040/Jovac_project.git
```

### Step 2: Navigate to Project Folder

```bash
cd Jovac_project
```

### Step 3: Create Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

## 🔄 Project Workflow

```text
       Upload CSV Dataset
               |
               ▼
        Dataset Analysis
               |
               ▼
         Data Cleaning
               |
               ▼
       Feature Preparation
               |
               ▼
        Select ML Model
          /         \
         ▼           ▼
       CTGAN        TVAE
          \         /
           ▼       ▼
      Model Training
               |
               ▼
    Synthetic Data Generation
               |
               ▼
      Quality Evaluation
               |
               ▼
    Statistical Visualization
               |
               ▼
       Download CSV File
```

## 📊 Quality Evaluation

The project uses SDMetrics to evaluate the quality of generated synthetic data.

The advanced quality report includes:

- **Overall Quality Score:** Provides an overall statistical quality assessment.
- **Column Shapes:** Evaluates similarity between individual column distributions.
- **Column Pair Trends:** Evaluates relationships between pairs of columns.

These metrics help assess how closely synthetic data represents the statistical characteristics of the original dataset.

## 📈 Expected Outcomes

- Generation of synthetic tabular datasets.
- Statistical similarity to original data.
- Evaluation of synthetic data quality.
- Reduced reliance on sharing original datasets.
- Support for machine learning experimentation.
- Easy dataset generation and download through a web interface.

## 🔐 Privacy Considerations

Synthetic data can help reduce direct exposure of original records. However, synthetic data is not automatically anonymous or guaranteed to be privacy-safe.

Further privacy testing is required before using generated data for sensitive applications.

## 🚀 Future Enhancements

- Advanced privacy risk evaluation.
- Support for additional synthetic data generation models.
- More detailed statistical evaluation.
- Support for larger and more diverse datasets.
- Improved dashboard and reporting features.

## 👨‍💻 Project Information

**Repository:** [Jovac_project](https://github.com/himanshu5040/Jovac_project)

**Project Title:** Synthetic Tabular Data Generator

**Primary Language:** Python

**Project Type:** AI/ML and Synthetic Data Generation
