# ============================================================
# MACHINE LEARNING CLASSIFICATION PROJECT
# Project: Airline Passenger Satisfaction Prediction
# Dataset: airline_satisfaction_linear.csv
# Target Variable: satisfaction
# ============================================================

# Install required libraries if needed:
# pip install pandas numpy matplotlib seaborn scikit-learn joblib

# ------------------------------------------------------------
# 1. IMPORT LIBRARIES
# ------------------------------------------------------------



import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)


# ------------------------------------------------------------
# 2. LOAD THE DATASET
# ------------------------------------------------------------

file_path = "airline_satisfaction_linear.csv"

df = pd.read_csv(file_path)

print("=" * 60)
print("DATASET LOADED SUCCESSFULLY")
print("=" * 60)

print("\nDataset shape:")
print(df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
df.info()


# ------------------------------------------------------------
# 3. INITIAL DATA ANALYSIS
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("DATA QUALITY REPORT")
print("=" * 60)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nTarget class distribution:")
print(df["satisfaction"].value_counts(dropna=False))

print("\nNumerical summary:")
print(df.describe().T)

print("\nCategorical column summary:")
print(df.describe(include="object").T)


# ------------------------------------------------------------
# 4. REMOVE DUPLICATE ROWS
# ------------------------------------------------------------

df = df.drop_duplicates().copy()

print("\nShape after removing duplicates:")
print(df.shape)


# ------------------------------------------------------------
# 5. BASIC DATA CLEANING
# ------------------------------------------------------------

# The target variable cannot be missing during model training.
df = df.dropna(subset=["satisfaction"]).copy()

# Remove records with impossible or unrealistic values.
df = df[
    (df["Age"] > 0) &
    (df["Age"] <= 110) &
    (df["Flight Distance"] > 0) &
    (df["Departure Delay in Minutes"] >= 0) &
    (
        df["Arrival Delay in Minutes"].isna() |
        (df["Arrival Delay in Minutes"] >= 0)
    )
].copy()

print("\nShape after cleaning:")
print(df.shape)

print("\nRemaining missing values:")
print(df.isnull().sum())


# ------------------------------------------------------------
# 6. EXPLORATORY DATA ANALYSIS
# ------------------------------------------------------------

sns.set_theme(style="whitegrid")

# Target variable distribution
plt.figure(figsize=(8, 5))
sns.countplot(
    data=df,
    x="satisfaction",
    hue="satisfaction",
    palette="Set2",
    legend=False
)

plt.title("Distribution of Passenger Satisfaction")
plt.xlabel("Satisfaction (False = Dissatisfied, True = Satisfied)")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.show()


# Satisfaction rate by travel class
plt.figure(figsize=(9, 5))

class_order = ["Eco", "Eco Plus", "Business"]
sns.barplot(
    data=df,
    x="Class",
    y="satisfaction",
    order=class_order,
    hue="Class",
    palette="Blues",
    legend=False
)

plt.title("Satisfaction Rate by Travel Class")
plt.xlabel("Travel Class")
plt.ylabel("Proportion Satisfied")
plt.tight_layout()
plt.show()


# Satisfaction rate by type of travel
plt.figure(figsize=(9, 5))

sns.barplot(
    data=df,
    x="Type of Travel",
    y="satisfaction",
    hue="Type of Travel",
    palette="Greens",
    legend=False
)

plt.title("Satisfaction Rate by Type of Travel")
plt.xlabel("Type of Travel")
plt.ylabel("Proportion Satisfied")
plt.tight_layout()
plt.show()


# Correlation heatmap for numerical columns
numeric_df = df.select_dtypes(include=np.number).copy()
numeric_df["satisfaction"] = df["satisfaction"].astype(int)

plt.figure(figsize=(14, 10))

sns.heatmap(
    numeric_df.corr(),
    annot=False,
    cmap="coolwarm",
    linewidths=0.3
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 7. SELECT FEATURES AND TARGET
# ------------------------------------------------------------

target_column = "satisfaction"

X = df.drop(columns=[target_column])
y = df[target_column].astype(int)

print("\nInput feature shape:", X.shape)
print("Target shape:", y.shape)

print("\nTarget variable:")
print(target_column)


# ------------------------------------------------------------
# 8. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# ------------------------------------------------------------

numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\nNumerical features:")
print(numerical_features)

print("\nCategorical features:")
print(categorical_features)


# ------------------------------------------------------------
# 9. TRAIN-TEST SPLIT
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])


# ------------------------------------------------------------
# 10. CREATE PREPROCESSING PIPELINES
# ------------------------------------------------------------

# Numerical pipeline:
# 1. Replace missing values with median (e.g., Arrival Delay in Minutes).
# 2. Standardize numerical features.
numerical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)


# Categorical pipeline:
# 1. Replace missing values with most frequent value.
# 2. Convert categories into one-hot encoded columns.
categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)


# Combine numerical and categorical preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            numerical_pipeline,
            numerical_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ],
    remainder="drop"
)


# ------------------------------------------------------------
# 11. CREATE CLASSIFICATION MODELS
# ------------------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Random Forest Classifier": RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}


# ------------------------------------------------------------
# 12. TRAIN AND EVALUATE MODELS
# ------------------------------------------------------------

results = []
trained_pipelines = {}

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print("TRAINING:", model_name)
    print("=" * 60)

    # Complete ML pipeline
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    # Train model
    model_pipeline.fit(X_train, y_train)

    # Generate predictions and probabilities
    y_pred = model_pipeline.predict(X_test)
    y_prob = model_pipeline.predict_proba(X_test)[:, 1]

    # Calculate classification metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    # Store results
    results.append(
        {
            "Model": model_name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1 Score": f1,
            "ROC-AUC": roc_auc
        }
    )

    trained_pipelines[model_name] = model_pipeline

    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Dissatisfied", "Satisfied"]))


# ------------------------------------------------------------
# 13. COMPARE MODEL PERFORMANCE
# ------------------------------------------------------------

results_df = pd.DataFrame(results)

# Higher F1 Score is better.
results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
).reset_index(drop=True)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(results_df.round(4))


# Visual comparison using F1 Score
plt.figure(figsize=(9, 5))

sns.barplot(
    data=results_df,
    x="Model",
    y="F1 Score",
    hue="Model",
    palette="viridis",
    legend=False
)

plt.title("Classification Model Comparison Using F1 Score")
plt.xlabel("Classification Model")
plt.ylabel("F1 Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 14. SELECT THE BEST MODEL
# ------------------------------------------------------------

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_pipelines[best_model_name]

print("\nBest model:", best_model_name)

best_predictions = best_model.predict(X_test)
best_probabilities = best_model.predict_proba(X_test)[:, 1]


# ------------------------------------------------------------
# 15. CONFUSION MATRIX
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    best_predictions,
    display_labels=["Dissatisfied", "Satisfied"],
    cmap="Blues",
    ax=ax
)

plt.title(f"Confusion Matrix\n{best_model_name}")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 16. ROC CURVE ANALYSIS
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 6))

for model_name, pipe in trained_pipelines.items():
    RocCurveDisplay.from_estimator(
        pipe,
        X_test,
        y_test,
        name=model_name,
        ax=ax
    )

plt.plot([0, 1], [0, 1], color="red", linestyle="--", label="Random Guess")
plt.title("ROC Curves — Airline Satisfaction Models")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 17. RANDOM FOREST FEATURE IMPORTANCE
# ------------------------------------------------------------

if best_model_name == "Random Forest Classifier":

    fitted_preprocessor = best_model.named_steps["preprocessor"]
    fitted_model = best_model.named_steps["model"]

    feature_names = fitted_preprocessor.get_feature_names_out()

    feature_importance_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": fitted_model.feature_importances_
        }
    )

    feature_importance_df = feature_importance_df.sort_values(
        by="Importance",
        ascending=False
    ).reset_index(drop=True)

    print("\nTop 15 important features:")
    print(feature_importance_df.head(15))

    plt.figure(figsize=(10, 7))

    top_features = feature_importance_df.head(15)

    sns.barplot(
        data=top_features,
        x="Importance",
        y="Feature",
        hue="Feature",
        palette="mako",
        legend=False
    )

    plt.title("Top 15 Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# 18. CREATE PREDICTION RESULT FILE
# ------------------------------------------------------------

prediction_results = X_test.copy()

prediction_results["Actual_Satisfaction"] = y_test.astype(bool).values
prediction_results["Predicted_Satisfaction"] = best_predictions.astype(bool)
prediction_results["Satisfaction_Probability"] = best_probabilities
prediction_results["Correct_Prediction"] = (
    prediction_results["Actual_Satisfaction"] ==
    prediction_results["Predicted_Satisfaction"]
)

prediction_results.to_csv(
    "airline_satisfaction_predictions.csv",
    index=False
)

print("\nPrediction results saved as:")
print("airline_satisfaction_predictions.csv")


# ------------------------------------------------------------
# 19. SAVE THE BEST MODEL
# ------------------------------------------------------------

joblib.dump(
    best_model,
    "airline_satisfaction_classification_model.pkl"
)

print("\nBest model saved as:")
print("airline_satisfaction_classification_model.pkl")


# ------------------------------------------------------------
# 20. LOAD THE MODEL AND MAKE A NEW PREDICTION
# ------------------------------------------------------------

loaded_model = joblib.load(
    "airline_satisfaction_classification_model.pkl"
)

# Example new passenger.
# All columns must match the columns used during training.
new_passenger = pd.DataFrame(
    {
        "Gender": ["Female"],
        "Customer Type": ["Loyal Customer"],
        "Age": [34],
        "Type of Travel": ["Business travel"],
        "Class": ["Business"],
        "Flight Distance": [1250],
        "Inflight wifi service": [4],
        "Departure/Arrival time convenient": [4],
        "Ease of Online booking": [4],
        "Gate location": [3],
        "Food and drink": [4],
        "Online boarding": [5],
        "Seat comfort": [4],
        "Inflight entertainment": [4],
        "On-board service": [5],
        "Leg room service": [4],
        "Baggage handling": [4],
        "Checkin service": [4],
        "Cleanliness": [4],
        "Departure Delay in Minutes": [5],
        "Arrival Delay in Minutes": [2.0]
    }
)

predicted_satisfaction = loaded_model.predict(new_passenger)[0]
satisfaction_prob = loaded_model.predict_proba(new_passenger)[0][1]

print("\n" + "=" * 60)
print("NEW PASSENGER PREDICTION")
print("=" * 60)

print(f"Predicted satisfaction : {bool(predicted_satisfaction)}")
print(f"Satisfaction probability: {satisfaction_prob * 100:.2f}%")