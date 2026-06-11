import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

#  Phase 1: Data Preparation & Cleaning

print("\n--- 1.1: Loading the Datasets ---")
train_path = "playground-series-s5e7/train.csv"
test_path = "playground-series-s5e7/test.csv"

train = pd.read_csv(train_path)
test = pd.read_csv(test_path)
print(" Data Loaded Successfully!")

print("\n--- 1.2: Exploratory Data Analysis (EDA) ---")

print("\nTraining data shape:", train.shape)
print("Testing data shape:", test.shape)

# Check for missing values to plan imputation strategy
print("\nMissing values (Train):")
print(train.isnull().sum())

# Visualize target: found highly imbalanced data (Extrovert >>> Introvert)
plt.figure(figsize=(6,4))
sns.countplot(x='Personality', data=train)
plt.title("Distribution of Personality Types (Imbalanced)")
plt.show()

# Separate columns into lists for streamlined processing
categorical_cols = train.select_dtypes(include='object').columns.tolist()
numeric_cols = train.select_dtypes(exclude='object').columns.tolist()

print("\nCategorical columns:", categorical_cols)
print("Numeric columns:", numeric_cols)

print("\n--- 1.3: Data Cleaning & Imputation ---")

# Save test_ids for the final submission file
test_ids = test['id']

# Drop 'id' column as it's an identifier, not a predictive feature
train.drop(columns=['id'], inplace=True)
test.drop(columns=['id'], inplace=True)
print(" 'id' column dropped; 'test_ids' saved.")

# Impute numeric columns with MEDIAN (robust to outliers)
print("\nImputing numeric NaNs with median...")
numeric_features = ['Time_spent_Alone', 'Social_event_attendance', 'Going_outside', 'Friends_circle_size', 'Post_frequency']
for col in numeric_features:
    median_val = train[col].median()
    train[col].fillna(median_val, inplace=True)
    test[col].fillna(median_val, inplace=True)

# Impute categorical columns with MODE (most frequent value)
print("Imputing categorical NaNs with mode...")
categorical_features = ['Stage_fear', 'Drained_after_socializing']
for col in categorical_features:
    mode_val = train[col].mode()[0]
    train[col].fillna(mode_val, inplace=True)
    test[col].fillna(mode_val, inplace=True)

print("All missing values (NaNs) have been filled. ")

print("\n--- 1.4: Encoding Data (Text to Numbers) ---")

# Use LabelEncoder to convert text features to numbers
# fit on train, then transform BOTH train and test to prevent data leakage
print("Encoding categorical features (Yes/No)...")
for col in categorical_features:
    le = LabelEncoder()
    train[col] = le.fit_transform(train[col])
    test[col] = le.transform(test[col])

# Encode the target variable 'Personality'
print("Encoding target variable (Personality)...")
le_personality = LabelEncoder()
train['Personality'] = le_personality.fit_transform(train['Personality'])
# We can check the classes: 0 = Extrovert, 1 = Introvert
# print(le_personality.classes_) 

print("All data is now numeric.")
print("\nFinal Data Check (Train Head):\n", train.head())


# Phase 2: Model Training & Evaluation

print("\n--- 2.1: Separate Features (X) and Target (y) ---")
# 'y' is the target, 'X' is all predictive features
y = train['Personality']
X = train.drop('Personality', axis=1)

print("Features (X) and Target (y) separated." )


print("\n--- 2.2: Create Train/Validation Split ---")
# Split data: 80% for training, 20% for validation
# Use stratify=y to ensure the split respects the imbalanced class distribution
# Use random_state=42 for reproducible results
X_train, X_val, y_train, y_val = train_test_split(
    X, 
    y, 
    test_size=0.2, 
    random_state=42,
    stratify=y 
)
print("Data split into 80% train and 20% validation sets. ")

print("\n--- 2.3: Scale Features ---")
# Use StandardScaler to "grade on a curve" (mean=0, std=1)
# This helps models like Logistic Regression perform better
scaler = StandardScaler()

# Fit on X_train ONLY, then transform X_train, X_val, and the final test set
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
test_scaled = scaler.transform(test)

print("All feature sets (train, val, test) have been scaled.")

print("\n--- 2.4: Train & Compare Models ---")

# --- Model 1: Logistic Regression ---
print("Training Model 1: Logistic Regression...")
# Use class_weight='balanced' to handle the imbalanced data
model_lr = LogisticRegression(class_weight='balanced', random_state=42)
model_lr.fit(X_train_scaled, y_train)
print("Model 1 trained. ")

# Evaluate Model 1
y_pred_lr = model_lr.predict(X_val_scaled)
accuracy_lr = accuracy_score(y_val, y_pred_lr)
print(f"\nModel 1 (Logistic Regression) Accuracy: {accuracy_lr * 100:.2f}%")
print("\nClassification Report (Logistic Regression):")
print(classification_report(y_val, y_pred_lr, target_names=['Extrovert (0)', 'Introvert (1)']))

# --- Model 2: Random Forest ---
print("\nTraining Model 2: Random Forest...")
# Use class_weight='balanced' and 100 trees
model_rf = RandomForestClassifier(
    n_estimators=100, 
    class_weight='balanced', 
    random_state=42
)
model_rf.fit(X_train_scaled, y_train)
print("Model 2 trained.")

# Evaluate Model 2
y_pred_rf = model_rf.predict(X_val_scaled)
accuracy_rf = accuracy_score(y_val, y_pred_rf)
print(f"\nModel 2 (Random Forest) Accuracy: {accuracy_rf * 100:.2f}%")
print("\nClassification Report (Random Forest):")
print(classification_report(y_val, y_pred_rf, target_names=['Extrovert (0)', 'Introvert (1)']))

# #Phase 3: Final Prediction & Submission

print("\n--- 3.1: Select Winning Model ---")
# Logistic Regression (97.17%) outperformed Random Forest (96.55%).
print("Winner: Logistic Regression (model_lr).")

print("\n--- 3.2: Generate Final Predictions ---")
# Use winning model to predict on the final test_scaled data
final_predictions_numeric = model_lr.predict(test_scaled)
print(f"Generated {len(final_predictions_numeric)} predictions.")

# Convert numeric predictions (0,1) back to text labels ("Extrovert", "Introvert")
final_predictions_text = le_personality.inverse_transform(final_predictions_numeric)
print("Predictions converted back to text labels.")

print("\n--- 3.3: Create Submission File ---")
# Combine the saved test_ids with the new text predictions
submission_df = pd.DataFrame({
    'id': test_ids,
    'Personality': final_predictions_text
})

# Save to CSV. index=False is critical to avoid an extra column.
submission_df.to_csv('submission.csv', index=False)

print("'submission.csv' file is ready!")
print(submission_df.head())

# Phase 4: Model Interpretation

print("\n--- 4.1: Feature Importance (Winner: Logistic Regression) ---")
# Get coefficients to see *which* features pushed the model
# and in *what direction* (positive=Introvert, negative=Extrovert)
lr_coeffs = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model_lr.coef_[0]
})
lr_coeffs['Strength'] = np.abs(lr_coeffs['Coefficient'])
lr_coeffs = lr_coeffs.sort_values(by='Strength', ascending=False)
print(lr_coeffs)

# Plot Logistic Regression importances
plt.figure(figsize=(8,5))
sns.barplot(
    x='Coefficient', 
    y='Feature', 
    data=lr_coeffs.sort_values(by='Coefficient', ascending=False)
)
plt.title("Feature Importance - Logistic Regression (Winner)")
plt.show()

print("\n--- 4.2: Feature Importance (Random Forest) ---")
# Get feature importances (pure strength, always positive)
feature_importances = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model_rf.feature_importances_
}).sort_values(by='Importance', ascending=False)
print(feature_importances)

# Plot Random Forest importances
plt.figure(figsize=(8,5))
sns.barplot(x='Importance', y='Feature', data=feature_importances)
plt.title("Feature Importance - Random Forest")
plt.show()

print("\n--- End of Task ---")