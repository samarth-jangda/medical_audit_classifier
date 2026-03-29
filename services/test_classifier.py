import numpy as np
import pandas as pd
import seaborn as sns
from prepare_feats import features
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import accuracy_score, log_loss
import joblib  # if your model was saved as .pkl

# -----------------------
# Configuration
# -----------------------
TEST_DATA_PATH = "data/test/md_audit_test_big.csv"  # replace with your unseen dataset
TARGET = "IsDenied"                        # target column in test data
MODEL_PKL_PATH = "data/models_1200/catboost_model.pkl"

# -----------------------
# Load Unseen Test Data
# -----------------------
test_df = pd.read_csv(TEST_DATA_PATH)
test_df = features(test_df)
test_df["NationalDrugCode"] = test_df["NationalDrugCode"].astype(str)



CAT_FEATURES = test_df.select_dtypes(include=["object", "category"]).columns
test_df[CAT_FEATURES] = (
            test_df[CAT_FEATURES]
            .fillna("missing")
            .astype(str)
        )

if "ClaimStatus" in test_df.columns:
    test_df.drop(columns = ["ClaimStatus"])

# Fill NaNs in categorical features
for col in CAT_FEATURES:
    test_df[col] = test_df[col].fillna("missing").astype(str)

# Split features and target
X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

# -----------------------
# Load Trained Model
# -----------------------
# Option 1: Load .cbm model
model = CatBoostClassifier()
model = joblib.load(MODEL_PKL_PATH)

# Option 2: Load .pkl model
# model = joblib.load(MODEL_PKL_PATH)

# -----------------------
# Create Pool for test
# -----------------------
test_pool = Pool(data=X_test, label=y_test, cat_features=CAT_FEATURES.to_list())

# -----------------------
# Make Predictions
# -----------------------
y_pred = model.predict(test_pool)
y_prob = model.predict_proba(test_pool)

# -----------------------
# Evaluate Metrics
# -----------------------
acc = accuracy_score(y_test, y_pred)
loss = log_loss(y_test, y_prob)

print(f"Test Accuracy on unseen data: {acc:.4f}")
print(f"Test LogLoss on unseen data: {loss:.4f}")


# Confidence score = probability corresponding to the predicted class
confidence_scores = [prob[pred] for prob, pred in zip(y_prob, y_pred)]

test_df['PredictedLabel'] = y_pred
test_df['ConfidenceScore'] = confidence_scores

test_df.to_csv("data/models_2000/model_testing.csv")
# Optional: view first 10 rows

# Map ClaimStatus to numeric for easy comparison
status_map = {0: "Paid", 1: 'Denied'}
test_df['ActualLabel'] = test_df['IsDenied'].map(status_map)

# Count actuals
actual_counts = test_df['ActualLabel'].value_counts().sort_index()  # 0,1
# Count predictions
pred_counts = test_df['PredictedLabel'].value_counts().sort_index()  # 0,1

# -----------------------
# Bar Plot
# -----------------------
labels = ['Paid', 'Denied']
x = range(len(labels))

plt.figure(figsize=(6,5))
plt.bar([i-0.15 for i in x], actual_counts, width=0.3, label='Actual', color='blue')
plt.bar([i+0.15 for i in x], pred_counts, width=0.3, label='Predicted', color='orange')

plt.xticks(x, labels)
plt.ylabel('Count')
plt.title('Actual vs Predicted Counts of Paid and Denied Claims')
plt.legend()
plt.show()

for col in CAT_FEATURES:
    X_test[col] = X_test[col].fillna("missing").astype(str)

# import shap

# explainer = shap.TreeExplainer(model)
# shap_values = explainer.shap_values(X_test)
# shap.summary_plot(shap_values, X_test)

# -----------------------
# Optional: Feature Importance
# -----------------------
feature_importances = model.get_feature_importance()
features = X_test.columns  # or training feature names

plt.figure(figsize=(10,6))
plt.barh(features, feature_importances)
plt.xlabel("Importance")
plt.title("CatBoost Feature Importance Across All Trees")
plt.show()

for f, imp in zip(X_test.columns, feature_importances):
    print(f"{f}: {imp:.2f}")