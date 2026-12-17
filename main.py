from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# بارگذاری مدل آموزش‌دیده
model = joblib.load("arrhythmia_model.pkl")

# نام ویژگی‌های موردنیاز مدل
features = [
    "heart_rate",
    "pr_interval",
    "qrs_duration",
    "qt_interval",
    "rr_variability",
    "st_elevation",
    "p_wave_amplitude",
    "t_wave_inversion",
    "lf_hf_ratio",
    "sdnn",
    "patient_age",
    "bmi",
    "cholesterol",
    "blood_pressure_sys",
    "blood_pressure_dia",
    "smoking_years",
    "fasting_glucose",
    "hemoglobin",
    "creatinine",
    "alt_enzyme"
]

@app.route("/", methods=["GET", "POST"])
def home():
    result = None

    if request.method == "POST":
        values = []

        for feature in features:
            values.append(float(request.form[feature]))

        input_data = pd.DataFrame([values], columns=features)

        prediction = model.predict(input_data)[0]

        if prediction == 1:
            result = "احتمال آریتمی در داده‌های واردشده وجود دارد."
        else:
            result = "مدل آریتمی را در داده‌های واردشده پیش‌بینی نکرده است."

    return render_template(
        "index.html",
        features=features,
        result=result
    )


if __name__ == "__main__":
    app.run(debug=True)