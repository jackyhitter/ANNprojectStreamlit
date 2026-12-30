# Customer Churn Prediction Using Deep Learning

A machine learning application that predicts whether a bank customer is likely to leave (churn) based on their demographic information, account details, and banking activity. The project uses an Artificial Neural Network (ANN) built with TensorFlow/Keras and provides an interactive prediction interface using Streamlit.

## Project Overview

Customer churn is an important challenge in the banking industry. Identifying customers who are likely to leave allows financial institutions to take proactive measures to improve customer retention.

This project uses historical customer data to train a deep learning model that predicts the probability of a customer churning.

Users can enter customer details through an interactive Streamlit interface and receive an instant churn prediction.

## Features

- **Deep Learning Model:** Artificial Neural Network (ANN) implemented using TensorFlow and Keras.
- **Customer Input Interface:** Interactive Streamlit application for entering customer information.
- **Geographical Encoding:** One-Hot Encoding for categorical geographical data.
- **Gender Encoding:** Label Encoding for gender.
- **Feature Scaling:** StandardScaler for numerical feature standardization.
- **Churn Probability:** Predicts the probability of a customer leaving the bank.
- **Binary Classification:** Classifies customers as likely or unlikely to churn based on a probability threshold of 0.5.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow / Keras | Deep learning model |
| Scikit-learn | Data preprocessing and feature scaling |
| Pandas | Data manipulation |
| NumPy | Numerical computations |
| Streamlit | Interactive web application |
| Pickle | Saving and loading preprocessing objects |

## Project Structure

```text
deep learning project/
│
├── app.py                       # Streamlit application
├── Churn_Modelling.csv          # Dataset (if included)
├── Churn_Modelling.ipynb        # Model development notebook
├── experiments.ipynb            # Experimentation notebook
├── prediction.ipynb             # Prediction experiments
│
├── model.h5                     # Trained ANN model
├── label_encoder_gender.pkl     # Saved gender encoder
├── onehot_encoder_geo.pkl       # Saved geography encoder
├── scaler.pkl                   # Saved StandardScaler
│
├── requirements.txt             # Project dependencies
└── README.md                    # Project documentation
```

## Model Workflow

The project follows the following machine learning pipeline:

1. **Data Preparation:** Load and explore customer data.
2. **Data Preprocessing:** Handle categorical and numerical features.
3. **Categorical Encoding:**
   - Label Encoding for Gender.
   - One-Hot Encoding for Geography.
4. **Feature Scaling:** Standardize input features using StandardScaler.
5. **Model Training:** Train an Artificial Neural Network using TensorFlow/Keras.
6. **Model Saving:** Save the trained model and preprocessing objects.
7. **Prediction:** Load the trained model and preprocessing objects in the Streamlit application.
8. **Deployment:** Provide customer churn predictions through an interactive interface.

## Input Features

The application accepts the following customer information:

| Feature | Description |
|---|---|
| Geography | Customer's geographical location |
| Gender | Customer's gender |
| Age | Customer's age |
| Balance | Customer's bank account balance |
| Credit Score | Customer's credit score |
| Estimated Salary | Customer's estimated salary |
| Tenure | Number of years with the bank |
| Number of Products | Number of bank products owned |
| Has Credit Card | Whether the customer owns a credit card |
| Is Active Member | Whether the customer is an active member |

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_REPOSITORY_NAME>
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser, where you can enter customer details and generate predictions.

## Prediction Logic

The trained ANN outputs a probability between 0 and 1.

The classification threshold is set to 0.5:

- Probability greater than 0.5: Customer is likely to churn.
- Probability less than or equal to 0.5: Customer is unlikely to churn.

The probability represents the model's estimated likelihood of customer churn.

## Model Artifacts

The following pre-trained artifacts are required to run the application:

- `model.h5`
- `label_encoder_gender.pkl`
- `onehot_encoder_geo.pkl`
- `scaler.pkl`

These files preserve the trained model and preprocessing transformations, ensuring that prediction-time inputs are processed consistently with the training pipeline.

## Future Improvements

- Improve model performance through hyperparameter tuning.
- Experiment with different ANN architectures.
- Add model evaluation metrics such as precision, recall, F1-score and ROC-AUC.
- Implement model explainability using SHAP.
- Deploy the application on Streamlit Community Cloud.
- Add customer segmentation and retention recommendations.

## Author

**Anunay Naman**

- GitHub: [jackyhitter](https://github.com/jackyhitter)
- LinkedIn: [Anunay Naman](https://www.linkedin.com/in/anunaynaman)

---

*This project demonstrates the application of deep learning, data preprocessing, and model deployment to a real-world customer retention problem.*