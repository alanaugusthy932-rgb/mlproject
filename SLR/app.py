from flask import Flask, render_template, request
import numpy as np

app = Flask(__name__)

# Training Data (Fixed inside code)
X = np.array([800, 1000, 1200, 1500, 1800])
Y = np.array([40, 50, 60, 75, 90])

# Calculate slope (m) and intercept (b)
m = ((len(X)*np.sum(X*Y)) - (np.sum(X)*np.sum(Y))) / \
    ((len(X)*np.sum(X*X)) - (np.sum(X)**2))

b = (np.sum(Y) - m*np.sum(X)) / len(X)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None

    if request.method == 'POST':
        try:
            area = float(request.form['area'])   # 👈 THIS IS IMPORTANT
            prediction = m * area + b
        except:
            prediction = "Invalid Input"

    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)