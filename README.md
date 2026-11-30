# Airline Passenger Satisfaction Prediction

An end-to-end machine learning classification project that predicts whether an airline passenger will be satisfied based on flight details, travel attributes, delays, and service ratings, complete with an interactive Streamlit web application.

## Problem Statement & Objective
Understanding what drives passenger satisfaction helps airlines improve onboard and ground operations, prioritize service upgrades, and retain loyal flyers. This project builds a binary classification pipeline to predict `satisfaction` (`True` = Satisfied, `False` = Dissatisfied) and compares a linear baseline model against an ensemble tree model.

## Dataset Overview
- **Dataset File:** `airline_satisfaction_linear.csv`
- **Total Records:** 129,880 rows (with 393 missing values in `Arrival Delay in Minutes` and no duplicate rows)
- **Target Variable:** `satisfaction` (`True`: ~43.45%, `False`: ~56.55%)
- **Input Features (21 columns):**
  - **Passenger & Trip Details:** `Gender`, `Customer Type`, `Age`, `Type of Travel`, `Class`, `Flight Distance`
  - **Flight Delays:** `Departure Delay in Minutes`, `Arrival Delay in Minutes`
  - **Service & Experience Ratings:** `Inflight wifi service`, `Departure/Arrival time convenient`, `Ease of Online booking`, `Gate location`, `Food and drink`, `Online boarding`, `Seat comfort`, `Inflight entertainment`, `On-board service`, `Leg room service`, `Baggage handling`, `Checkin service`, `Cleanliness`

## Machine Learning Pipeline & Models
1. **Data Cleaning & Train-Test Split:** Removes duplicate rows and invalid/impossible values, separates features (`X`) and target (`y`), and performs a stratified 80/20 train-test split.
2. **Preprocessing (`ColumnTransformer` + `Pipeline`):**
   - **Numerical features:** Median imputation (`SimpleImputer(strategy="median")`) followed by feature scaling (`StandardScaler`).
   - **Categorical features:** Most-frequent imputation (`SimpleImputer(strategy="most_frequent")`) followed by one-hot encoding (`OneHotEncoder(handle_unknown="ignore")`).
3. **Models Evaluated:**
   - **Logistic Regression** (baseline linear classifier)
   - **Random Forest Classifier** (ensemble tree classifier with feature importance extraction)
4. **Evaluation Metrics & Outputs:** Evaluates Accuracy, Precision, Recall, F1 Score, and ROC-AUC; generates confusion matrix and ROC curve plots; exports test predictions to `airline_satisfaction_predictions.csv`; and saves the top-performing pipeline to `airline_satisfaction_classification_model.pkl`.

## Project Structure
- `project.py` — End-to-end data exploration, cleaning, visualization, model training, evaluation, and model export script
- `app.py` — Interactive Streamlit web app for predicting satisfaction on new passenger inputs
- `airline_satisfaction_classification_model.pkl` — Saved trained scikit-learn pipeline
- `airline_satisfaction_predictions.csv` — Test set predictions and satisfaction probabilities
- `requirements.txt` — Python dependencies required to run the project

## How to Run Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
