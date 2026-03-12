from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

app = Flask(__name__)

# Load dataset
data = pd.read_csv("house_price_slr.csv")

X = data[['area']]
y = data['price']

poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

model = LinearRegression()
model.fit(X_poly, y)


@app.route("/", methods=["GET","POST"])
def home():

    prediction = None

    if request.method == "POST":

        area = float(request.form["area"])

        area_array = np.array([[area]])
        area_poly = poly.transform(area_array)

        prediction = model.predict(area_poly)[0]

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)