import pickle
from flask import Flask, request, jsonify, app, render_template, url_for
import numpy as np

app = Flask(__name__)
regmodel = pickle.load(open('LinearRegression.pkl', 'rb'))
scaler = pickle.load(open('scaling.pkl', 'rb'))


@app.route('/')
def index():
    return render_template('home.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json['data']
    print(data)
    print(np.array(list(data.values())).reshape(1,-1))
    new_data = scaler.transform(np.array(list(data.values())).reshape(1,-1))
    print(new_data)
    prediction = regmodel.predict(new_data)
    print(prediction[0])
    return jsonify({'prediction': prediction[0]})

if __name__ == '__main__':
    app.run(debug=True)
