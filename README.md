# Medical Insurance Claim Prediction

A Machine Learning regression project that predicts medical insurance claim amounts based on an individual's demographic and health-related attributes. The project includes exploratory data analysis, data preprocessing, model comparison, hyperparameter tuning, experiment tracking with MLflow, and an interactive Streamlit web application.

## Project Overview

The objective is to estimate insurance claim amounts using features such as age, gender, BMI, blood pressure, diabetic status, number of children, smoking status, and region.

A Random Forest Regressor was selected as the best-performing base model among the evaluated regression algorithms and subsequently tuned using GridSearchCV.

## Features

- **Exploratory Data Analysis (EDA):** Analyzes claim distributions and relationships between insurance claims and individual features.
- **Data Preprocessing:** Handles missing values, scales numerical features, and one-hot encodes categorical features.
- **Feature Analysis:** Examines the relationships between smoking, age, BMI, region, and claim amounts.
- **Model Comparison:** Evaluates Linear Regression, Random Forest, Support Vector Regression (SVR), and XGBoost.
- **Hyperparameter Tuning:** Optimizes the Random Forest model using GridSearchCV with five-fold cross-validation.
- **Target Transformation:** Applies a log transformation to the target variable to reduce skewness.
- **Experiment Tracking:** Uses MLflow to track model evaluation metrics, hyperparameters, and model runs.
- **Interactive Web Application:** Uses Streamlit to accept user inputs and display predicted claim amounts.

## Tech Stack

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- MLflow
- Joblib
- Streamlit

## Dataset Features

| Feature         | Description                             |
| --------------- | --------------------------------------- |
| `age`           | Age of the individual                   |
| `gender`        | Gender                                  |
| `bmi`           | Body Mass Index                         |
| `bloodpressure` | Blood pressure                          |
| `diabetic`      | Diabetic status                         |
| `children`      | Number of children                      |
| `smoker`        | Smoking status                          |
| `region`        | Residential region                      |
| `claim`         | Target variable: insurance claim amount |

The `Id` column is removed during data cleaning. Missing values in the features are handled by the preprocessing pipeline.

## Project Workflow

1. **Data Loading and Cleaning** — Load the dataset, inspect data types, check duplicates, and remove the identifier column.
2. **Exploratory Data Analysis** — Analyze numerical distributions, categorical variables, correlations, and relationships with claim amounts.
3. **Data Preprocessing** — Impute missing numerical values using the mean, scale numerical features using StandardScaler, impute categorical values using the most frequent category, and encode categorical features using OneHotEncoder.
4. **Train-Test Split** — Split the data into training and testing sets using an 80:20 ratio.
5. **Model Comparison** — Evaluate four regression models using five-fold cross-validation.
6. **Hyperparameter Tuning** — Tune the Random Forest Regressor using GridSearchCV.
7. **Model Evaluation** — Evaluate the selected model using R², Root Mean Squared Error (RMSE), and Mean Absolute Error (MAE).
8. **Experiment Tracking** — Log experiment metrics, parameters, and the tuned model with MLflow.
9. **Model Serialization** — Save the fitted preprocessor and tuned model using Joblib.
10. **Deployment Interface** — Load the saved artifacts in Streamlit and generate predictions from user-provided inputs.

## Model Performance

The following results were obtained during experimentation:

| Metric                   |   Result |
| ------------------------ | -------: |
| Best cross-validation R² |   0.7947 |
| Test R²                  |   0.8403 |
| Test RMSE                | 5,121.64 |
| Test MAE                 | 3,501.72 |

The tuned Random Forest model achieved a test R² of approximately 0.84. The cross-validation score of approximately 0.79 provides a more conservative indication of expected performance on unseen data.

_Note: These are results from the current notebook run. Performance may vary with changes to the dataset, preprocessing, or training configuration._

## Project Structure

```text
medical-insurance-claim-prediction/
│
├── app.py
├── notebook.ipynb
├── insurance.csv
├── requirements.txt
├── README.md
│
└── models/
    └── best_model.pkl
```

The `models/` directory contains the serialized preprocessing pipeline and tuned model required by the Streamlit application.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/visheshshera/medical-insurance-claim-prediction
cd medical-insurance-claim-prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

Ensure both model artifacts are present inside the `models/` directory, then run:

```bash
streamlit run app.py
```

The application will open in your browser, allowing you to enter the required features and obtain a predicted claim amount.

## Running the Notebook

To explore the analysis and reproduce the model training process, open `notebook.ipynb` in Jupyter Notebook or VS Code.

Ensure `insurance.csv` is available at the path expected by the notebook. Run the cells to perform EDA, compare models, tune the selected model, evaluate its performance, and save the artifacts.

The saved artifacts must be placed in the `models/` directory for the Streamlit application to load them.

## Limitations

- Predictions depend on the quality and representativeness of the training dataset.
- The model estimates claim amounts and should not be treated as a guarantee of actual insurance payouts.
- Performance on new populations or different insurance datasets may vary.
- Predicted amounts use the same currency and scale as the target variable in the training dataset.

## Future Improvements

- Add automated model training and evaluation pipelines.
- Implement unit tests and input validation.
- Add model monitoring and data drift detection.
- Set up CI/CD for automated testing and deployment.
- Deploy the Streamlit application to a cloud hosting platform.

## Disclaimer

This project is intended for educational and portfolio purposes. Predictions are estimates generated by a machine learning model and are not professional medical, financial, or insurance advice.
