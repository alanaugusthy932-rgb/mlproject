import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Sample dataset
data = {
    "bedrooms": [2,3,4,5,3,4],
    "bathrooms": [1,2,3,4,2,3],
    "area": [800,1200,1500,2000,1100,1600],
    "price": [150000,250000,350000,450000,230000,370000]
}

df = pd.DataFrame(data)

X = df[["bedrooms","bathrooms","area"]]
y = df["price"]

model = LinearRegression()
model.fit(X,y)

# Save model
pickle.dump(model, open("model.pkl","wb"))

print("Model trained and saved")