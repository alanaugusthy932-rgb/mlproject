import os

import numpy as np
from flask import Flask, render_template, request
from sklearn.linear_model import LinearRegression

app = Flask(__name__, template_folder="template")

# Dataset with multiple features: area, bedrooms, bathrooms
X = np.array([
    [800, 2, 1],
    [1000, 3, 2],
    [1200, 3, 2],
    [1500, 4, 3],
    [1800, 4, 3]
])
prices = np.array([40, 50, 60, 75, 90])

# Train Model
model = LinearRegression()
model.fit(X, prices)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        area = float(request.form["area"])
        bedrooms = int(request.form["bedrooms"])
        bathrooms = int(request.form["bathrooms"])
        prediction = round(model.predict([[area, bedrooms, bathrooms]])[0], 2)

    return render_template("index.html", prediction=prediction)

# 🔥 VERY IMPORTANT PART
if __name__ == "__main__":
    app.run(
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "5001")),
        debug=os.getenv("FLASK_DEBUG", "0") == "1",
    )
