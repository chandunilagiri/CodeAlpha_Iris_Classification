import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder

# =========================
# Load Dataset
# =========================

df = pd.read_csv("Iris.csv")

print("Dataset Preview:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# Remove Id Column
if "Id" in df.columns:
    df = df.drop("Id", axis=1)

# =========================
# Pair Plot
# =========================

sns.pairplot(df, hue="Species")

plt.savefig("pairplot.png")

plt.show()

# =========================
# Label Encoding
# =========================

encoder = LabelEncoder()

df["Species"] = encoder.fit_transform(df["Species"])

# =========================
# Features and Target
# =========================

X = df.drop("Species", axis=1)

y = df["Species"]

# =========================
# Split Dataset
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# Random Forest Model
# =========================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# Predictions
# =========================

y_pred = model.predict(X_test)

# =========================
# Accuracy
# =========================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\nAccuracy:",
      round(accuracy * 100, 2),
      "%")

# =========================
# Classification Report
# =========================

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=encoder.classes_
    )
)

# =========================
# Confusion Matrix
# =========================

cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_
)

plt.title("Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.savefig("confusion_matrix.png")

plt.show()

# =========================
# New Flower Prediction
# =========================

sample = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(sample)

print(
    "\nPredicted Species:",
    encoder.inverse_transform(prediction)[0]
)