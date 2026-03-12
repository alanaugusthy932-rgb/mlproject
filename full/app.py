from flask import Flask,render_template,request
import models

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict',methods=['POST'])
def predict():

    model = request.form['model']

    if model == "slr":
        x = float(request.form['area'])
        result = models.slr_predict(x)

    elif model == "mlr":
        area = float(request.form['area'])
        bedrooms = float(request.form['bedrooms'])
        result = models.mlr_predict(area,bedrooms)

    elif model == "poly":
        x = float(request.form['area'])
        result = models.polynomial_predict(x)

    elif model == "knn":
        h = float(request.form['hours'])
        a = float(request.form['attendance'])
        result = models.knn_predict(h,a)

    elif model == "logistic":
        h = float(request.form['hours'])
        a = float(request.form['attendance'])
        result = models.logistic_predict(h,a)

    return render_template('index.html',prediction=result)


if __name__ == "__main__":
    app.run(debug=True)