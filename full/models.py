import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline


def slr_predict(x):
    data = pd.read_csv("data/house_price_slr.csv")
    X = data[['area']]
    y = data['price']

    model = LinearRegression()
    model.fit(X,y)

    return model.predict([[x]])[0]


def mlr_predict(area,bedrooms):
    data = pd.read_csv("data/house_price_slr.csv")
    X = data[['area','bedrooms']]
    y = data['price']

    model = LinearRegression()
    model.fit(X,y)

    return model.predict([[area,bedrooms]])[0]


def polynomial_predict(x):
    data = pd.read_csv("data/house_price_slr.csv")
    X = data[['area']]
    y = data['price']

    model = make_pipeline(PolynomialFeatures(2),LinearRegression())
    model.fit(X,y)

    return model.predict([[x]])[0]


def knn_predict(hours,attendance):
    data = pd.read_csv("data/student_data.csv")

    X = data[['hours_studied','attendance']]
    y = data['pass']

    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X,y)

    return model.predict([[hours,attendance]])[0]


def logistic_predict(hours,attendance):
    data = pd.read_csv("data/student_data.csv")

    X = data[['hours_studied','attendance']]
    y = data['pass']

    model = LogisticRegression()
    model.fit(X,y)

    return model.predict([[hours,attendance]])[0]