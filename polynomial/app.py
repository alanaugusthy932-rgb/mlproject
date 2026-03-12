import os
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent

data = pd.read_csv(BASE_DIR / "house_price_slr.csv")
X = data[["area_sqft"]]
y = data["price_lakhs"]

poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)
model = LinearRegression()
model.fit(X_poly, y)


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        area = float(request.form["area"])
        prediction = round(model.predict(poly.transform([[area]]))[0], 2)

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "5003")),
        debug=os.getenv("FLASK_DEBUG", "0") == "1",
    )
