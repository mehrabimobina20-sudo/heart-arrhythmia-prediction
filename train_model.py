import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# خواندن فایل داده‌ها
data = pd.read_csv("hurt.csv")

# جدا کردن ویژگی‌ها و ستون هدف
X = data.drop(columns=["patient_id", "arrhythmia"])
y = data["arrhythmia"]

# تقسیم داده‌ها به آموزش و آزمون
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ساخت مدل درخت تصمیم
model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

# آموزش مدل
model.fit(X_train, y_train)

# پیش‌بینی
predictions = model.predict(X_test)

# ارزیابی مدل
print("Accuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# ذخیره مدل
joblib.dump(model, "arrhythmia_model.pkl")

print("\nModel saved successfully!")