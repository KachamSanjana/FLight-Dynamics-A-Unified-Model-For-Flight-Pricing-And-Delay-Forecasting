from flask import Flask, request, render_template
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('delay.html')

@app.route('/result', methods=['POST'])
def predict():
    try:
        inputs = []

        # Get form data
        fl_num = int(request.form.get('fno'))  # Use as feature
        month = int(request.form.get('month'))
        dayofmonth = int(request.form.get('daym')) 
        dayofweek = int(request.form.get('dayw'))

        sdeptime = int(request.form.get('sdt'))  # Scheduled departure time
        adeptime = int(request.form.get('adt'))  # Actual departure time
        arrtime = int(request.form.get('sat'))   # Scheduled arrival time

        # Departure delay label
        depdelay = adeptime - sdeptime
        dep_delay_label = 0 if depdelay < 15 else 1

        # Add all features in correct order (total 16)
        inputs.append(fl_num)
        inputs.extend([month, dayofmonth, dayofweek, dep_delay_label, arrtime])

        # Origin/Destination encoding
        origin = request.form.get("org")
        dest = request.form.get("dest")

        origin_map = {"ATL": [1, 0, 0, 0, 0],
                      "DTW": [0, 1, 0, 0, 0],
                      "JFK": [0, 0, 1, 0, 0],
                      "MSP": [0, 0, 0, 1, 0],
                      "SEA": [0, 0, 0, 0, 1]}
        dest_map = {"ATL": [1, 0, 0, 0, 0],
                    "DTW": [0, 1, 0, 0, 0],
                    "JFK": [0, 0, 1, 0, 0],
                    "MSP": [0, 0, 0, 1, 0],
                    "SEA": [0, 0, 0, 0, 1]}

        inputs.extend(origin_map.get(origin, [0, 0, 0, 0, 0]))
        inputs.extend(dest_map.get(dest, [0, 0, 0, 0, 0]))

        # Predict
        prediction = preprocessP(inputs)

        return render_template('delay.html', prediction=prediction, flight_no=fl_num)

    except Exception as e:
        return f"Error: {e}"

def preprocessP(inputs):
    test_data = np.array(inputs).reshape((1, 16))  # Using 16 features
    trained_model = joblib.load('random_forest_model_delay.pkl')

    columns = ['FL_NUM', 'MONTH', 'DAY_OF_MONTH', 'DAY_OF_WEEK', 'DEP_DEL15',
               'CRS_ARR_TIME', 'ORIGIN_ATL', 'ORIGIN_DTW', 'ORIGIN_JFK',
               'ORIGIN_MSP', 'ORIGIN_SEA', 'DEST_ATL', 'DEST_DTW',
               'DEST_JFK', 'DEST_MSP', 'DEST_SEA']

    df = pd.DataFrame(data=test_data, columns=columns)
    result = trained_model.predict(df)
    return "Delayed" if result[0] == 1 else "On Time"

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
