import numpy as np
import os
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import PolynomialFeatures

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent

# ==========================================
# 1. Load Datasets
# ==========================================
student_data = pd.read_csv(BASE_DIR / "student_data.csv")
house_data = pd.read_csv(BASE_DIR / "house_price_slr.csv")

# ==========================================
# 2. Train Models Globally
# ==========================================

# --- KNN Model ---
X_knn = student_data[['hours_studied', 'attendance']]
y_knn = student_data['pass']
knn_model = KNeighborsClassifier(n_neighbors=3)
knn_model.fit(X_knn, y_knn)

# --- Logistic Regression Model ---
log_model = LogisticRegression()
log_model.fit(X_knn, y_knn)

# --- MLR Model (Multiple Linear Regression) ---
# Dataset with multiple features: area, bedrooms, bathrooms
X_mlr = np.array([
    [800, 2, 1],
    [1000, 3, 2],
    [1200, 3, 2],
    [1500, 4, 3],
    [1800, 4, 3]
])
y_mlr = np.array([40, 50, 60, 75, 90])
mlr_model = LinearRegression()
mlr_model.fit(X_mlr, y_mlr)

# --- SLR Model (Simple Linear Regression) ---
# Training Data (Fixed inside code from SLR)
X_slr = np.array([800, 1000, 1200, 1500, 1800])
Y_slr = np.array([40, 50, 60, 75, 90])
slr_m = ((len(X_slr)*np.sum(X_slr*Y_slr)) - (np.sum(X_slr)*np.sum(Y_slr))) / \
    ((len(X_slr)*np.sum(X_slr*X_slr)) - (np.sum(X_slr)**2))
slr_b = (np.sum(Y_slr) - slr_m*np.sum(X_slr)) / len(X_slr)

# --- Polynomial Regression Model ---
X_poly_base = house_data[['area_sqft']]
y_poly_base = house_data['price_lakhs']
poly_feat = PolynomialFeatures(degree=2)
X_poly_transformed = poly_feat.fit_transform(X_poly_base)
poly_model = LinearRegression()
poly_model.fit(X_poly_transformed, y_poly_base)


# ==========================================
# 3. Define Routes
# ==========================================
@app.route("/", methods=["GET", "POST"])
def home():
    predictions = {
        "knn": None,
        "logistic": None,
        "mlr": None,
        "slr": None,
        "poly": None
    }

    if request.method == "POST":
        try:
            # Get Student Data
            hours = request.form.get("hours")
            attendance = request.form.get("attendance")
            if hours and attendance:
                h = float(hours)
                a = float(attendance)
                features = np.array([[h, a]])
                knn_res = knn_model.predict(features)
                predictions["knn"] = "Pass" if knn_res[0] == 1 else "Fail"
                log_res = log_model.predict(features)
                predictions["logistic"] = "Pass" if log_res[0] == 1 else "Fail"

            # Get House Data
            area = request.form.get("area")
            bedrooms = request.form.get("bedrooms")
            bathrooms = request.form.get("bathrooms")
            
            if area:
                a_sq = float(area)
                predictions["slr"] = round(slr_m * a_sq + slr_b, 2)
                
                area_array = np.array([[a_sq]])
                area_poly = poly_feat.transform(area_array)
                predictions["poly"] = round(poly_model.predict(area_poly)[0], 2)
                
                if bedrooms and bathrooms:
                    b_bed = int(bedrooms)
                    b_bath = int(bathrooms)
                    predictions["mlr"] = round(mlr_model.predict([[a_sq, b_bed, b_bath]])[0], 2)

        except Exception as e:
            print("Error parsing inputs:", e)

    return render_template("index.html", predictions=predictions)

if __name__ == "__main__":
    app.run(
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "5004")),
        debug=os.getenv("FLASK_DEBUG", "0") == "1",
    )
