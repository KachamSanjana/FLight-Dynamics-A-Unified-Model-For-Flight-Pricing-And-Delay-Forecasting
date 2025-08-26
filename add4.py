
from flask import Flask, request, render_template, redirect, url_for, session, flash
import pandas as pd
import numpy as np
import joblib
import pickle
import sqlite3
from flask_bcrypt import Bcrypt
from flask_session import Session

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key'  # Replace with a secure random key
app.config['SESSION_TYPE'] = 'filesystem'
Session(app)
bcrypt = Bcrypt(app)

# Initialize SQLite database and predefine a user
def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL
    )''')
    # Check if the admin user exists; if not, create it
    c.execute('SELECT username FROM users WHERE username = ?', ('admin',))
    if not c.fetchone():
        hashed_password = bcrypt.generate_password_hash('password123').decode('utf-8')
        c.execute('INSERT INTO users (username, password) VALUES (?, ?)', ('admin', hashed_password))
    conn.commit()
    conn.close()

init_db()

# Load models
price_model = pickle.load(open("random_forest_model.pkl", "rb"))
price_model_columns = pickle.load(open("columns.pkl", "rb"))
delay_model = joblib.load("random_forest_model_delay.pkl")

@app.route('/')
def index():
    return render_template('home page.html', username=session.get('username'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if not username or not password:
            flash('Please enter both username and password.', 'error')
            return render_template('login.html')
        
        # Check credentials
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute('SELECT password FROM users WHERE username = ?', (username,))
        user = c.fetchone()
        conn.close()
        
        if user and bcrypt.check_password_hash(user[0], password):
            session['username'] = username
            flash(f'Welcome, {username}!', 'success')
            return redirect(url_for('delay_form'))  # Redirect to /delay
        else:
            flash('Invalid username or password.', 'error')
            return render_template('login.html')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    flash('You have been logged out.', 'success')
    return redirect(url_for('index'))

# Flight Price Prediction Routes
@app.route("/price", methods=["GET"])
def price_form():
    return render_template("home.html", username=session.get('username'))

@app.route("/predict_price", methods=["POST"])
def predict_price():
    try:
        # Date_of_Journey
        date_dep = request.form["Dep_Time"]
        J_day = int(pd.to_datetime(date_dep, format="%Y-%m-%dT%H:%M").day)
        J_month = int(pd.to_datetime(date_dep, format="%Y-%m-%dT%H:%M").month)

        # Departure
        Dep_hour = int(pd.to_datetime(date_dep, format="%Y-%m-%dT%H:%M").hour)
        Dep_min = int(pd.to_datetime(date_dep, format="%Y-%m-%dT%H:%M").minute)

        # Arrival
        date_arr = request.form["Arrival_Time"]
        Arrival_hour = int(pd.to_datetime(date_arr, format="%Y-%m-%dT%H:%M").hour)
        Arrival_min = int(pd.to_datetime(date_arr, format="%Y-%m-%dT%H:%M").minute)

        # Duration
        dur_hour = abs(Arrival_hour - Dep_hour)
        dur_min = abs(Arrival_min - Dep_min)

        # Total Stops
        Total_stops = int(request.form["stops"])

        # Airline encoding
        airline = request.form['airline']
        airline_encoding = {
            'Jet Airways': [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            'IndiGo': [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            'Air India': [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            'Multiple carriers': [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            'SpiceJet': [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            'Vistara': [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
            'GoAir': [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            'Multiple carriers Premium economy': [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
            'Jet Airways Business': [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
            'Vistara Premium economy': [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
            'Trujet': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
        }
        airline_encoded = airline_encoding.get(airline, [0]*11)

        # Source encoding
        source = request.form["Source"]
        source_encoding = {
            'Delhi': [1, 0, 0, 0],
            'Kolkata': [0, 1, 0, 0],
            'Mumbai': [0, 0, 1, 0],
            'Chennai': [0, 0, 0, 1]
        }
        source_encoded = source_encoding.get(source, [0]*4)

        # Destination encoding
        destination = request.form["Destination"]
        destination_encoding = {
            'Cochin': [1, 0, 0, 0, 0],
            'Delhi': [0, 1, 0, 0, 0],
            'Hyderabad': [0, 0, 1, 0, 0],
            'Kolkata': [0, 0, 0, 1, 0],
            'New Delhi': [0, 0, 0, 0, 1]
        }
        destination_encoded = destination_encoding.get(destination, [0]*5)

        # Prepare the input for prediction
        input_features = [
            Total_stops,
            J_day,
            J_month,
            Dep_hour,
            Dep_min,
            Arrival_hour,
            Arrival_min,
            dur_hour,
            dur_min,
            *airline_encoded,
            *source_encoded,
            *destination_encoded
        ]

        # Predict the flight price
        prediction = price_model.predict([input_features])
        output = round(prediction[0], 2)

        return render_template('home.html', prediction_text=f"Your Flight price is Rs. {output}", username=session.get('username'))

    except Exception as e:
        return render_template('home.html', prediction_text=f"Error: {str(e)}", username=session.get('username'))

# Flight Delay Prediction Routes
@app.route("/delay", methods=["GET"])
def delay_form():
    return render_template('delay.html', username=session.get('username'))

@app.route('/predict_delay', methods=['POST'])
def predict_delay():
    try:
        inputs = []

        # Get form data
        fl_num = int(request.form.get('fno'))
        month = int(request.form.get('month'))
        dayofmonth = int(request.form.get('daym'))
        dayofweek = int(request.form.get('dayw'))

        sdeptime = int(request.form.get('sdt'))
        adeptime = int(request.form.get('adt'))
        arrtime = int(request.form.get('sat'))

        # Departure delay label
        depdelay = adeptime - sdeptime
        dep_delay_label = 0 if depdelay < 15 else 1

        # Add all features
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
        test_data = np.array(inputs).reshape((1, 16))
        columns = ['FL_NUM', 'MONTH', 'DAY_OF_MONTH', 'DAY_OF_WEEK', 'DEP_DEL15',
                   'CRS_ARR_TIME', 'ORIGIN_ATL', 'ORIGIN_DTW', 'ORIGIN_JFK',
                   'ORIGIN_MSP', 'ORIGIN_SEA', 'DEST_ATL', 'DEST_DTW',
                   'DEST_JFK', 'DEST_MSP', 'DEST_SEA']
        df = pd.DataFrame(data=test_data, columns=columns)
        result = delay_model.predict(df)
        prediction = "Delayed" if result[0] == 1 else "On Time"

        return render_template('delay.html', prediction=prediction, flight_no=fl_num, username=session.get('username'))

    except Exception as e:
        return render_template('delay.html', prediction_text=f"Error: {str(e)}", username=session.get('username'))

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)