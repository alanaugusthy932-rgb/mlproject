import numpy as np
import os
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent

# Load dataset
data = pd.read_csv(BASE_DIR / "student_data.csv")

X = data[['hours_studied', 'attendance']]
y = data['pass']

# Train Logistic Regression model
model = LogisticRegression()
model.fit(X, y)

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None

    if request.method == "POST":

        hours = float(request.form["hours"])
        attendance = float(request.form["attendance"])

        features = np.array([[hours, attendance]])

        result = model.predict(features)

        if result[0] == 1:
            prediction = "Pass"
        else:
            prediction = "Fail"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "5002")),
        debug=os.getenv("FLASK_DEBUG", "0") == "1",
    )
