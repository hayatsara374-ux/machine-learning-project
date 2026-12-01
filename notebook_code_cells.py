"""
Early Diabetes Status Classification using BRFSS 2015.
Companion source extracted from the submitted Colab notebook.

For a complete run, use Code/ML_Project.ipynb in Google Colab and upload
Data Set.zip when prompted. The notebook contains the complete ordered workflow.
This companion script preserves the main analysis and modelling code cells.
"""

# Step 1: Import the required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings("ignore")

# Set random value for consistent results
np.random.seed(42)

print("Libraries imported successfully!")



# Step 3: Check uploaded file

print("Uploaded file name:")

for file_name in uploaded.keys():
    print(file_name)



# Step 5: Load the dataset

file_path = "diabetes_data/diabetes_012_health_indicators_BRFSS2015.csv"

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)




# Step 6: Display the first five rows

df.head()



# Display all column names

print("Total columns:", len(df.columns))

print("\nColumn names:")

for column in df.columns:
    print(column)



# Step 7: Check dataset information

df.info()



# Step 8: Check missing values

missing_values = df.isnull().sum()

print(missing_values)



# Step 9: Check duplicate records

duplicate_count = df.duplicated().sum()

print("Total duplicate records:", duplicate_count)



# Step 10: Remove duplicate rows

df_clean = df.drop_duplicates()

print("Original dataset rows:", len(df))
print("Rows after removing duplicates:", len(df_clean))
print("Duplicate rows removed:", len(df) - len(df_clean))



# Step 11: Count records in each diabetes category

print("Diabetes class distribution:")

print(df_clean["Diabetes_012"].value_counts().sort_index())



# Calculate percentage of each category

print("Percentage of each diabetes category:")

print(df_clean["Diabetes_012"].value_counts(normalize=True).sort_index() * 100)



# Step 13: Plot diabetes class distribution

class_counts = df_clean["Diabetes_012"].value_counts().sort_index()

class_counts.plot(kind="bar", figsize=(8, 5))

plt.title("Diabetes Class Distribution")
plt.xlabel("Diabetes Category")
plt.ylabel("Number of Records")

plt.xticks(
    ticks=[0, 1, 2],
    labels=["No Diabetes", "Prediabetes", "Diabetes"],
    rotation=0
)

plt.show()



# Step 14: Calculate average BMI for each category

average_bmi = df_clean.groupby("Diabetes_012")["BMI"].mean()

print("Average BMI by diabetes category:")
print(average_bmi)



# Compare class distribution in both datasets

print("Original Dataset:")
print(df["Diabetes_012"].value_counts().sort_index())

print("\nCleaned Dataset:")
print(df_clean["Diabetes_012"].value_counts().sort_index())



# Select the original dataset for our project

df = df.copy()

print("Dataset selected successfully!")
print("Total records:", len(df))
print("Total columns:", len(df.columns))



# Step 15: Display descriptive statistics

df.describe()



# Step 16: BMI distribution

plt.figure(figsize=(8, 5))

plt.hist(df["BMI"], bins=30)

plt.title("Distribution of BMI")
plt.xlabel("BMI")
plt.ylabel("Number of Respondents")

plt.show()



# Step 17: Compare BMI across diabetes categories

plt.figure(figsize=(8, 5))

sns.boxplot(
    x="Diabetes_012",
    y="BMI",
    data=df
)

plt.title("BMI Comparison Across Diabetes Categories")
plt.xlabel("Diabetes Category")
plt.ylabel("BMI")

plt.xticks(
    [0, 1, 2],
    ["No Diabetes", "Prediabetes", "Diabetes"]
)

plt.show()



# Step 18: Check extreme BMI values

print("Minimum BMI:", df["BMI"].min())
print("Maximum BMI:", df["BMI"].max())

high_bmi = df[df["BMI"] > 50]

print("Records with BMI above 50:", len(high_bmi))



# Step 19: Compare high BMI records by diabetes category

high_bmi = df[df["BMI"] > 50]

print("High BMI records by diabetes category:")

print(high_bmi["Diabetes_012"].value_counts().sort_index())



# Step 20: Compare high blood pressure across categories

bp_percentage = df.groupby("Diabetes_012")["HighBP"].mean() * 100

print("Percentage of respondents with high blood pressure:")

print(bp_percentage)



# Step 21: Compare high cholesterol across categories

cholesterol_percentage = df.groupby("Diabetes_012")["HighChol"].mean() * 100

print("Percentage of respondents with high cholesterol:")

print(cholesterol_percentage)



# Step 22: Compare physical activity across categories

activity_percentage = df.groupby("Diabetes_012")["PhysActivity"].mean() * 100

print("Percentage of respondents doing physical activity:")

print(activity_percentage)



# Step 23: Calculate average general health score

health_score = df.groupby("Diabetes_012")["GenHlth"].mean()

print("Average general health score:")

print(health_score)



health_score = df.groupby("Diabetes_012")["GenHlth"].mean()

health_score.plot(kind="bar", figsize=(8, 5))

plt.title("Average General Health by Diabetes Category")
plt.xlabel("Diabetes Category")
plt.ylabel("Average General Health Score")
plt.xticks(
    ticks=[0, 1, 2],
    labels=["No Diabetes", "Prediabetes", "Diabetes"],
    rotation=0
)

plt.show()



walk_percentage = df.groupby("Diabetes_012")["DiffWalk"].mean() * 100

print("Difficulty walking percentage:")
print(walk_percentage)



walk_percentage.plot(kind="bar", figsize=(8, 5))

plt.title("Difficulty Walking by Diabetes Category")
plt.xlabel("Diabetes Category")
plt.ylabel("Percentage of People")
plt.xticks(
    ticks=[0, 1, 2],
    labels=["No Diabetes", "Prediabetes", "Diabetes"],
    rotation=0
)

plt.show()



age_average = df.groupby("Diabetes_012")["Age"].mean()

print("Average age category:")
print(age_average)



age_average.plot(kind="bar", figsize=(8, 5))

plt.title("Average Age Category by Diabetes Category")
plt.xlabel("Diabetes Category")
plt.ylabel("Average Age Category")
plt.xticks(
    ticks=[0, 1, 2],
    labels=["No Diabetes", "Prediabetes", "Diabetes"],
    rotation=0
)

plt.show()



education_average = df.groupby("Diabetes_012")["Education"].mean()

print("Average education category:")
print(education_average)



education_average.plot(kind="bar", figsize=(8, 5))

plt.title("Average Education Category by Diabetes Category")
plt.xlabel("Diabetes Category")
plt.ylabel("Average Education Category")
plt.xticks(
    ticks=[0, 1, 2],
    labels=["No Diabetes", "Prediabetes", "Diabetes"],
    rotation=0
)

plt.show()




income_average = df.groupby("Diabetes_012")["Income"].mean()

print("Average income category:")
print(income_average)



income_average.plot(kind="bar", figsize=(8, 5))

plt.title("Average Income Category by Diabetes Category")
plt.xlabel("Diabetes Category")
plt.ylabel("Average Income Category")
plt.xticks(
    ticks=[0, 1, 2],
    labels=["No Diabetes", "Prediabetes", "Diabetes"],
    rotation=0
)

plt.show()



correlation = df.corr()

plt.figure(figsize=(18, 14))

sns.heatmap(
    correlation,
    cmap="coolwarm",
    linewidths=0.3
)

plt.title("Correlation Heatmap of Diabetes Dataset")
plt.show()



target_correlation = df.corr()["Diabetes_012"].sort_values(
    ascending=False
)

print("Correlation with Diabetes:")
print(target_correlation)



X = df.drop("Diabetes_012", axis=1)

y = df["Diabetes_012"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)



print("Target class distribution:")
print(y.value_counts())

print("\nTarget class percentages:")
print(y.value_counts(normalize=True) * 100)



from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())


from sklearn.utils.class_weight import compute_class_weight

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(zip(classes, weights))

print("Class weights:")
print(class_weights)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Training data scaled:", X_train_scaled.shape)
print("Testing data scaled:", X_test_scaled.shape)

from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report

baseline_model = DummyClassifier(strategy="most_frequent")

baseline_model.fit(X_train, y_train)

baseline_predictions = baseline_model.predict(X_test)

print("Baseline Accuracy:", accuracy_score(y_test, baseline_predictions))

print("\nClassification Report:")
print(classification_report(y_test, baseline_predictions, zero_division=0))

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

logistic_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

logistic_model.fit(X_train_scaled, y_train)

logistic_predictions = logistic_model.predict(X_test_scaled)

print("Logistic Regression Accuracy:",
      accuracy_score(y_test, logistic_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    logistic_predictions,
    zero_division=0
))

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

decision_tree_model = DecisionTreeClassifier(
    class_weight="balanced",
    random_state=42
)

decision_tree_model.fit(X_train, y_train)

decision_tree_predictions = decision_tree_model.predict(X_test)

print("Decision Tree Accuracy:",
      accuracy_score(y_test, decision_tree_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    decision_tree_predictions,
    zero_division=0
))

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

random_forest_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

random_forest_model.fit(X_train, y_train)

random_forest_predictions = random_forest_model.predict(X_test)

print("Random Forest Accuracy:",
      accuracy_score(y_test, random_forest_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    random_forest_predictions,
    zero_division=0
))

from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report

# Assign a weight to each training record
sample_weights = y_train.map(class_weights)

# Create the model
naive_bayes_model = GaussianNB()

# Train the model
naive_bayes_model.fit(
    X_train_scaled,
    y_train,
    sample_weight=sample_weights
)

# Make predictions
naive_bayes_predictions = naive_bayes_model.predict(X_test_scaled)

# Evaluate the model
print("Gaussian Naive Bayes Accuracy:",
      accuracy_score(y_test, naive_bayes_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    naive_bayes_predictions,
    zero_division=0
))

from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

svm_model = LinearSVC(
    class_weight="balanced",
    random_state=42,
    max_iter=5000
)

svm_model.fit(X_train_scaled, y_train)

svm_predictions = svm_model.predict(X_test_scaled)

print("SVM Accuracy:",
      accuracy_score(y_test, svm_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    svm_predictions,
    zero_division=0
))

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

model_results = {
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gaussian Naive Bayes",
        "SVM"
    ],
    "Accuracy": [
        accuracy_score(y_test, logistic_predictions),
        accuracy_score(y_test, decision_tree_predictions),
        accuracy_score(y_test, random_forest_predictions),
        accuracy_score(y_test, naive_bayes_predictions),
        accuracy_score(y_test, svm_predictions)
    ],
    "Macro F1": [
        f1_score(y_test, logistic_predictions, average="macro"),
        f1_score(y_test, decision_tree_predictions, average="macro"),
        f1_score(y_test, random_forest_predictions, average="macro"),
        f1_score(y_test, naive_bayes_predictions, average="macro"),
        f1_score(y_test, svm_predictions, average="macro")
    ]
}

results_df = pd.DataFrame(model_results)

print(results_df.round(4))

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

param_grid = {
    "max_depth": [10, 20, None],
    "min_samples_split": [2, 10],
    "min_samples_leaf": [1, 5, 10],
    "max_features": ["sqrt", None],
    "class_weight": ["balanced", "balanced_subsample"]
}

random_search = RandomizedSearchCV(
    estimator=rf_model,
    param_distributions=param_grid,
    n_iter=6,
    scoring="f1_macro",
    cv=3,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

random_search.fit(X_train, y_train)

print("Best Parameters:")
print(random_search.best_params_)

print("\nBest Cross Validation Macro F1:")
print(random_search.best_score_)

best_rf_model = random_search.best_estimator_

tuned_rf_predictions = best_rf_model.predict(X_test)

print("Tuned Random Forest Accuracy:",
      accuracy_score(y_test, tuned_rf_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    tuned_rf_predictions,
    zero_division=0
))

from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV

svm_model_tuning = LinearSVC(
    class_weight="balanced",
    random_state=42,
    max_iter=5000
)

param_grid = {
    "C": [0.01, 0.1, 1, 10]
}

svm_search = GridSearchCV(
    estimator=svm_model_tuning,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=3,
    n_jobs=-1,
    verbose=1
)

svm_search.fit(X_train_scaled, y_train)

print("Best Parameters:")
print(svm_search.best_params_)

print("\nBest Cross Validation Macro F1:")
print(svm_search.best_score_)

best_svm_model = svm_search.best_estimator_

tuned_svm_predictions = best_svm_model.predict(X_test_scaled)

print("Tuned SVM Accuracy:",
      accuracy_score(y_test, tuned_svm_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    tuned_svm_predictions,
    zero_division=0
))

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

weighted_rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    min_samples_leaf=5,
    max_features="sqrt",
    class_weight={
        0.0: 0.4,
        1.0: 50,
        2.0: 2.4
    },
    random_state=42,
    n_jobs=-1
)

weighted_rf_model.fit(X_train, y_train)

weighted_rf_predictions = weighted_rf_model.predict(X_test)

print("Weighted Random Forest Accuracy:",
      accuracy_score(y_test, weighted_rf_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    weighted_rf_predictions,
    zero_division=0
))

from imblearn.over_sampling import RandomOverSampler

oversampler = RandomOverSampler(
    sampling_strategy={
        1.0: 15000,
        2.0: 50000
    },
    random_state=42
)

X_train_resampled, y_train_resampled = oversampler.fit_resample(
    X_train,
    y_train
)

print("Original training distribution:")
print(y_train.value_counts())

print("\nResampled training distribution:")
print(y_train_resampled.value_counts())

print("\nResampled training shape:", X_train_resampled.shape)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

oversampled_rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    min_samples_leaf=5,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)

oversampled_rf_model.fit(
    X_train_resampled,
    y_train_resampled
)

oversampled_rf_predictions = oversampled_rf_model.predict(X_test)

print("Oversampled Random Forest Accuracy:",
      accuracy_score(y_test, oversampled_rf_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    oversampled_rf_predictions,
    zero_division=0
))

from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, oversampled_rf_predictions)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Diabetes", "Prediabetes", "Diabetes"],
    yticklabels=["No Diabetes", "Prediabetes", "Diabetes"]
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Confusion Matrix: Oversampled Random Forest")

plt.show()

from xgboost import XGBClassifier

print("XGBoost imported successfully!")

from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report

xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=-1
)

# Calculate sample weights using training class weights
xgb_sample_weights = y_train.map(class_weights)

# Train the model
xgb_model.fit(
    X_train,
    y_train,
    sample_weight=xgb_sample_weights
)

# Make predictions
xgb_predictions = xgb_model.predict(X_test)

# Evaluate the model
print("XGBoost Accuracy:", accuracy_score(y_test, xgb_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    xgb_predictions,
    zero_division=0
))

from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

xgb_cm = confusion_matrix(y_test, xgb_predictions)

plt.figure(figsize=(7, 5))

sns.heatmap(
    xgb_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Diabetes", "Prediabetes", "Diabetes"],
    yticklabels=["No Diabetes", "Prediabetes", "Diabetes"]
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Confusion Matrix: XGBoost")

plt.show()

from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)
from sklearn.preprocessing import label_binarize

# Calculate specificity for each class
cm = confusion_matrix(y_test, xgb_predictions)

specificity = []

for i in range(3):
    true_negative = cm.sum() - (cm[i, :].sum() + cm[:, i].sum() - cm[i, i])
    false_positive = cm[:, i].sum() - cm[i, i]

    class_specificity = true_negative / (true_negative + false_positive)
    specificity.append(class_specificity)

print("Specificity for each class:")
print("No Diabetes:", round(specificity[0], 4))
print("Prediabetes:", round(specificity[1], 4))
print("Diabetes:", round(specificity[2], 4))

# Calculate ROC AUC and PR AUC
y_test_binary = label_binarize(y_test, classes=[0, 1, 2])
xgb_probabilities = xgb_model.predict_proba(X_test)

roc_auc = roc_auc_score(
    y_test_binary,
    xgb_probabilities,
    average="macro",
    multi_class="ovr"
)

pr_auc = average_precision_score(
    y_test_binary,
    xgb_probabilities,
    average="macro"
)

print("\nROC AUC:", round(roc_auc, 4))
print("PR AUC:", round(pr_auc, 4))

from sklearn.metrics import roc_curve, precision_recall_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt

y_test_binary = label_binarize(y_test, classes=[0, 1, 2])

xgb_probabilities = xgb_model.predict_proba(X_test)

class_names = ["No Diabetes", "Prediabetes", "Diabetes"]

# ROC Curves
plt.figure(figsize=(8, 6))

for i in range(3):
    fpr, tpr, thresholds = roc_curve(
        y_test_binary[:, i],
        xgb_probabilities[:, i]
    )

    roc_score = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        label=class_names[i] + " (AUC = " + str(round(roc_score, 3)) + ")"
    )

plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves for XGBoost")
plt.legend()
plt.show()


# Precision Recall Curves
plt.figure(figsize=(8, 6))

for i in range(3):
    precision, recall, thresholds = precision_recall_curve(
        y_test_binary[:, i],
        xgb_probabilities[:, i]
    )

    plt.plot(
        recall,
        precision,
        label=class_names[i]
    )

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision Recall Curves for XGBoost")
plt.legend()
plt.show()

# Check available prediction variables

prediction_variables = [
    name for name in globals()
    if "prediction" in name.lower()
]

print("Available prediction variables:")

for name in prediction_variables:
    print(name)

# Final model comparison using the correct test feature format for each model

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)
from sklearn.preprocessing import label_binarize
import pandas as pd
import numpy as np

# Store predictions from every experiment
predictions = {
    "Baseline": baseline_predictions,
    "Logistic Regression": logistic_predictions,
    "Decision Tree": decision_tree_predictions,
    "Random Forest": random_forest_predictions,
    "Gaussian Naive Bayes": naive_bayes_predictions,
    "SVM": svm_predictions,
    "Tuned Random Forest": tuned_rf_predictions,
    "Tuned SVM": tuned_svm_predictions,
    "Weighted Random Forest": weighted_rf_predictions,
    "Oversampled Random Forest": oversampled_rf_predictions,
    "XGBoost": xgb_predictions
}

# Match each trained model with the correct test features.
# Models trained with StandardScaler must receive X_test_scaled.
model_inputs = {
    "Logistic Regression": X_test_scaled,
    "Decision Tree": X_test,
    "Random Forest": X_test,
    "Gaussian Naive Bayes": X_test_scaled,
    "SVM": X_test_scaled,
    "Tuned Random Forest": X_test,
    "Tuned SVM": X_test_scaled,
    "Weighted Random Forest": X_test,
    "Oversampled Random Forest": X_test,
    "XGBoost": X_test
}

models_for_comparison = {
    "Logistic Regression": logistic_model,
    "Decision Tree": decision_tree_model,
    "Random Forest": random_forest_model,
    "Gaussian Naive Bayes": naive_bayes_model,
    "SVM": svm_model,
    "Tuned Random Forest": best_rf_model,
    "Tuned SVM": best_svm_model,
    "Weighted Random Forest": weighted_rf_model,
    "Oversampled Random Forest": oversampled_rf_model,
    "XGBoost": xgb_model
}

y_test_binary = label_binarize(y_test, classes=[0, 1, 2])
results = []

for name, prediction in predictions.items():

    accuracy = accuracy_score(y_test, prediction)
    precision = precision_score(
        y_test, prediction, average="macro", zero_division=0
    )
    recall = recall_score(
        y_test, prediction, average="macro", zero_division=0
    )
    macro_f1 = f1_score(
        y_test, prediction, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(
        y_test, prediction, average="weighted", zero_division=0
    )

    # Calculate macro specificity using a one versus rest approach
    cm = confusion_matrix(y_test, prediction, labels=[0, 1, 2])
    specificity_values = []

    for i in range(3):
        true_negative = (
            cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        )
        false_positive = cm[:, i].sum() - cm[i, i]
        specificity_values.append(
            true_negative / (true_negative + false_positive)
        )

    macro_specificity = np.mean(specificity_values)

    # Calculate ROC AUC and PR AUC from continuous model scores.
    # The baseline has no probability or decision scores, so its AUC is N/A.
    roc_auc = np.nan
    pr_auc = np.nan

    if name in models_for_comparison:
        model = models_for_comparison[name]
        test_features = model_inputs[name]

        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(test_features)
        elif hasattr(model, "decision_function"):
            scores = model.decision_function(test_features)
        else:
            scores = None

        if scores is not None:
            roc_auc = roc_auc_score(
                y_test_binary, scores, average="macro"
            )
            pr_auc = average_precision_score(
                y_test_binary, scores, average="macro"
            )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Specificity": macro_specificity,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1,
        "ROC AUC": roc_auc,
        "PR AUC": pr_auc
    })

comparison_df = pd.DataFrame(results)

print("COMPLETE MODEL COMPARISON")
display(comparison_df.round(4))


import matplotlib.pyplot as plt
import numpy as np

model_names = comparison_df["Model"]

accuracy = comparison_df["Accuracy"]
macro_f1 = comparison_df["Macro F1"]

x = np.arange(len(model_names))
width = 0.35

plt.figure(figsize=(14, 6))

plt.bar(
    x - width/2,
    accuracy,
    width,
    label="Accuracy"
)

plt.bar(
    x + width/2,
    macro_f1,
    width,
    label="Macro F1"
)

plt.xlabel("Machine Learning Models")
plt.ylabel("Score")
plt.title("Performance Comparison of Machine Learning Models")

plt.xticks(x, model_names, rotation=45, ha="right")
plt.legend()
plt.tight_layout()
plt.show()

# Get feature importance from Random Forest

feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": oversampled_rf_model.feature_importances_
})

# Sort features by importance
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

# Display top 10 features
print("Top 10 Important Features:")
display(feature_importance.head(10).round(4))

# Plot feature importance
plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_importance.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Important Features in Random Forest")
plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

# Final model selection based on Macro F1

# SVM achieved the highest Macro F1 in the current comparison.
# This selection does not mean it performs best for every class.

final_model = best_svm_model
final_predictions = tuned_svm_predictions
final_model_name = "Tuned SVM"

print("Selected model:", final_model_name)
print("Accuracy:", round(accuracy_score(y_test, final_predictions), 4))
print("Macro F1:", round(f1_score(
    y_test, final_predictions, average="macro", zero_division=0
), 4))

print("\\nFinal Classification Report:")
print(classification_report(
    y_test,
    final_predictions,
    target_names=["No Diabetes", "Prediabetes", "Diabetes"],
    zero_division=0
))

# Final confusion matrix
final_cm = confusion_matrix(y_test, final_predictions, labels=[0, 1, 2])

plt.figure(figsize=(7, 5))
sns.heatmap(
    final_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Diabetes", "Prediabetes", "Diabetes"],
    yticklabels=["No Diabetes", "Prediabetes", "Diabetes"]
)
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Confusion Matrix: Selected Model (Tuned SVM)")
plt.tight_layout()
plt.show()

print("Note: The selected model has the highest Macro F1 in this comparison,")
print("but Prediabetes detection remains weak. Do not interpret this model")
print("as a clinical diagnostic tool.")

