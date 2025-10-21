
# Description:
#   This script loads the Iris dataset, preprocesses it,
#   trains a Decision Tree model, and evaluates its accuracy.
# ============================================

# --- Step 1: Import Libraries ---
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# --- Step 2: Load Dataset ---
df = pd.read_csv("iris.csv")   # Make sure iris.csv is in the same folder
print("✅ Data loaded successfully!")
print(df.head(), "\n")

# --- Step 3: Check Missing Values ---
print("Missing values per column:")
print(df.isnull().sum(), "\n")

# --- Step 4: Drop the ID Column ---
if 'Id' in df.columns:
    df.drop('Id', axis=1, inplace=True)

# --- Step 5: Encode Species Labels ---
encoder = LabelEncoder()
df['Species'] = encoder.fit_transform(df['Species'])

print("Label encoding mapping:")
for i, label in enumerate(encoder.classes_):
    print(f"  {i} -> {label}")
print("\n")

# --- Step 6: Split Dataset ---
X = df.drop("Species", axis=1)
y = df["Species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size: {len(X_train)} rows, Test size: {len(X_test)} rows\n")

# --- Step 7: Train the Model ---
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
print("🌳 Decision Tree model trained successfully!\n")

# --- Step 8: Evaluate Model ---
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')

print("--- Evaluation ---")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}\n")

print("Classification report:")
print(classification_report(y_test, y_pred, target_names=encoder.classes_))

# --- Step 9: Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, cmap="Blues", fmt='d',
            xticklabels=encoder.classes_,
            yticklabels=encoder.classes_)
plt.title("Confusion Matrix - Decision Tree")
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.savefig("confusion_matrix.png")
plt.show()
