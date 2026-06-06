from flask import Flask, render_template, request, session, redirect, url_for, flash, jsonify
import pickle
import numpy as np
import pandas as pd
from collections import Counter
from tensorflow.keras.models import load_model
import requests
import speech_recognition as sr
from googletrans import Translator
from gtts import gTTS
import os
import time
import sqlite3
from datetime import datetime

# ================= Flask App Setup ===================
app = Flask(__name__)
app.secret_key = 'abcd123'

# ================= SQLite Database Setup ===================
def get_db_connection():
    conn = sqlite3.connect('agriculture_app.db')
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create predictions table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            crop_name TEXT NOT NULL,
            nitrogen REAL,
            phosphorus REAL,
            potassium REAL,
            temperature REAL,
            humidity REAL,
            ph_value REAL,
            rainfall REAL,
            yield_prediction REAL,
            location TEXT,
            weather_data TEXT,
            fertilizer_recommendation TEXT,
            remedies TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    conn.commit()
    conn.close()

# Initialize database
init_db()

# ================= Load Models & Scalers ===================
# Load crop prediction model
model = load_model('lstm_crop_model.h5')
scaler = pickle.load(open('scaler.pickle', 'rb'))
crop_mapping = {
    'Rice': 0, 'Maize': 1, 'ChickPea': 2, 'KidneyBeans': 3, 'PigeonPeas': 4, 
    'MothBeans': 5, 'MungBean': 6, 'Blackgram': 7, 'Lentil': 8, 'Pomegranate': 9, 
    'Banana': 10, 'Mango': 11, 'Grapes': 12, 'Watermelon': 13, 'Muskmelon': 14, 
    'Apple': 15, 'Orange': 16, 'Papaya': 17, 'Coconut': 18, 'Cotton': 19, 
    'Jute': 20, 'Coffee': 21
}
reverse_crop_mapping = {v: k for k, v in crop_mapping.items()}

# ================= Weather API Configuration ===================
WEATHER_API_KEY = '4c426f721ee5e945a873921db23b4d26'  
WEATHER_API_URL = 'http://api.openweathermap.org/data/2.5/weather'

# ================= Fertilizer Recommendations Database ===================
fertilizer_recommendations = {
    'Rice': {
        'N': 'Urea (46% N) - 120 kg/ha',
        'P': 'Single Superphosphate (16% P2O5) - 60 kg/ha', 
        'K': 'Muriate of Potash (60% K2O) - 40 kg/ha',
        'pesticides': 'Buprofezin for planthopper control'
    },
    'Maize': {
        'N': 'Urea (46% N) - 150 kg/ha',
        'P': 'DAP (18% N, 46% P2O5) - 60 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 50 kg/ha',
        'pesticides': 'Lambda-cyhalothrin for corn borer'
    },
    'ChickPea': {
        'N': 'No additional N needed (fixes nitrogen)',
        'P': 'DAP (18% N, 46% P2O5) - 40 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 30 kg/ha',
        'pesticides': 'Imidacloprid for aphids'
    },
    'KidneyBeans': {
        'N': 'Urea (46% N) - 80 kg/ha',
        'P': 'DAP (18% N, 46% P2O5) - 50 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 35 kg/ha',
        'pesticides': 'Chlorpyrifos for bean beetles'
    },
    'PigeonPeas': {
        'N': 'Urea (46% N) - 90 kg/ha',
        'P': 'DAP (18% N, 46% P2O5) - 45 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 30 kg/ha',
        'pesticides': 'Cypermethrin for pod borers'
    },
    'MothBeans': {
        'N': 'Urea (46% N) - 70 kg/ha',
        'P': 'Single Superphosphate (16% P2O5) - 40 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 25 kg/ha',
        'pesticides': 'Spinosad for leaf miners'
    },
    'MungBean': {
        'N': 'Urea (46% N) - 75 kg/ha',
        'P': 'DAP (18% N, 46% P2O5) - 45 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 28 kg/ha',
        'pesticides': 'Imidacloprid for aphids'
    },
    'Blackgram': {
        'N': 'Urea (46% N) - 85 kg/ha',
        'P': 'DAP (18% N, 46% P2O5) - 48 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 32 kg/ha',
        'pesticides': 'Chlorpyrifos for pod borers'
    },
    'Lentil': {
        'N': 'Urea (46% N) - 60 kg/ha',
        'P': 'DAP (18% N, 46% P2O5) - 35 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 25 kg/ha',
        'pesticides': 'Lambda-cyhalothrin for weevils'
    },
    'Pomegranate': {
        'N': 'Urea (46% N) - 100 kg/ha',
        'P': 'DAP (18% N, 46% P2O5) - 50 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 40 kg/ha',
        'pesticides': 'Abamectin for fruit borers'
    },
    'Banana': {
        'N': 'Urea (46% N) - 200 kg/ha',
        'P': 'DAP (18% N, 46% P2O5) - 80 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 150 kg/ha',
        'pesticides': 'Imidacloprid for aphids and thrips'
    },
    'Mango': {
        'N': 'Urea (46% N) - 180 kg/ha',
        'P': 'DAP (18% N, 46% P2O5) - 70 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 120 kg/ha',
        'pesticides': 'Spinosad for fruit flies'
    },
    'Grapes': {
        'N': 'Urea (46% N) - 150 kg/ha',
        'P': 'DAP (18% N, 46% P2O5) - 60 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 100 kg/ha',
        'pesticides': 'Bifenthrin for grape berry moths'
    },
    'Watermelon': {
        'N': 'Urea (46% N) - 120 kg/ha',
        'P': 'DAP (18% N, 46% P2O5) - 50 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 40 kg/ha',
        'pesticides': 'Spinosad for cucumber beetles'
    },
    'Muskmelon': {
        'N': 'Urea (46% N) - 110 kg/ha',
        'P': 'DAP (18% N, 46% P2O5) - 45 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 35 kg/ha',
        'pesticides': 'Imidacloprid for aphids'
    },
    'Apple': {
        'N': 'Urea (46% N) - 160 kg/ha',
        'P': 'DAP (18% N, 46% P2O5) - 70 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 120 kg/ha',
        'pesticides': 'Abamectin for codling moths'
    },
    'Orange': {
        'N': 'Urea (46% N) - 140 kg/ha',
        'P': 'DAP (18% N, 46% P2O5) - 60 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 100 kg/ha',
        'pesticides': 'Spinosad for citrus leafminers'
    },
    'Papaya': {
        'N': 'Urea (46% N) - 130 kg/ha',
        'P': 'DAP (18% N, 46% P2O5) - 55 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 80 kg/ha',
        'pesticides': 'Imidacloprid for papaya mealybugs'
    },
    'Coconut': {
        'N': 'Urea (46% N) - 250 kg/ha',
        'P': 'DAP (18% N, 46% P2O5) - 100 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 200 kg/ha',
        'pesticides': 'Bifenthrin for coconut mites'
    },
    'Cotton': {
        'N': 'Urea (46% N) - 180 kg/ha',
        'P': 'DAP (18% N, 46% P2O5) - 70 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 60 kg/ha',
        'pesticides': 'Lambda-cyhalothrin for bollworms'
    },
    'Jute': {
        'N': 'Urea (46% N) - 100 kg/ha',
        'P': 'DAP (18% N, 46% P2O5) - 50 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 40 kg/ha',
        'pesticides': 'Spinosad for jute semiloopers'
    },
    'Coffee': {
        'N': 'Urea (46% N) - 120 kg/ha',
        'P': 'DAP (18% N, 46% P2O5) - 60 kg/ha',
        'K': 'Muriate of Potash (60% K2O) - 80 kg/ha',
        'pesticides': 'Abamectin for coffee berry borers'
    }
}

# ================= Remedies Database ===================
remedies = {
    'Rice': {
        'low_yield': 'Improve water management, ensure proper drainage, and use high-yield varieties',
        'disease': 'Apply fungicide for blast disease, practice crop rotation',
        'pest_attack': 'Use biological control methods, apply appropriate pesticides at recommended doses'
    },
    'Maize': {
        'low_yield': 'Ensure optimal planting density, improve soil fertility',
        'disease': 'Use fungicides for leaf blight, practice crop rotation',
        'pest_attack': 'Monitor for pests regularly, use targeted insecticides'
    },
    'ChickPea': {
        'low_yield': 'Improve soil pH, ensure proper inoculation with rhizobia',
        'disease': 'Apply fungicides for root rot, use resistant varieties',
        'pest_attack': 'Use biological controls, apply insecticides when threshold reached'
    },
    'KidneyBeans': {
        'low_yield': 'Optimize sowing time and spacing, ensure proper irrigation',
        'disease': 'Apply fungicide for rust control, use disease-resistant varieties',
        'pest_attack': 'Use neem-based pesticides, practice integrated pest management'
    },
    'PigeonPeas': {
        'low_yield': 'Ensure proper spacing and plant density',
        'disease': 'Apply fungicides for wilt diseases',
        'pest_attack': 'Use targeted insecticides for pod borers'
    },
    'MothBeans': {
        'low_yield': 'Improve soil structure and fertility',
        'disease': 'Apply fungicides for powdery mildew',
        'pest_attack': 'Use biological control methods for leaf miners'
    },
    'MungBean': {
        'low_yield': 'Ensure proper irrigation and nutrient management',
        'disease': 'Apply fungicides for powdery mildew',
        'pest_attack': 'Use insecticides for aphid control'
    },
    'Blackgram': {
        'low_yield': 'Optimize nitrogen application, improve soil structure',
        'disease': 'Apply fungicides for leaf spot',
        'pest_attack': 'Use targeted insecticides for pod borers'
    },
    'Lentil': {
        'low_yield': 'Improve soil pH and fertility',
        'disease': 'Apply fungicides for ascochyta blight',
        'pest_attack': 'Use insecticides for weevil control'
    },
    'Pomegranate': {
        'low_yield': 'Ensure proper pruning and nutrient management',
        'disease': 'Apply fungicides for fruit rot',
        'pest_attack': 'Use targeted insecticides for fruit borers'
    },
    'Banana': {
        'low_yield': 'Improve soil fertility and water management',
        'disease': 'Apply fungicides for Panama disease',
        'pest_attack': 'Use integrated pest management for aphids and thrips'
    },
    'Mango': {
        'low_yield': 'Ensure proper pruning and nutrient management',
        'disease': 'Apply fungicides for anthracnose',
        'pest_attack': 'Use targeted insecticides for fruit flies'
    },
    'Grapes': {
        'low_yield': 'Ensure proper vine management and nutrient balance',
        'disease': 'Apply fungicides for powdery mildew',
        'pest_attack': 'Use targeted insecticides for grape berry moths'
    },
    'Watermelon': {
        'low_yield': 'Ensure proper irrigation and soil preparation',
        'disease': 'Apply fungicides for downy mildew',
        'pest_attack': 'Use biological controls for cucumber beetles'
    },
    'Muskmelon': {
        'low_yield': 'Improve soil fertility and water management',
        'disease': 'Apply fungicides for powdery mildew',
        'pest_attack': 'Use insecticides for aphid control'
    },
    'Apple': {
        'low_yield': 'Ensure proper pruning and nutrient management',
        'disease': 'Apply fungicides for apple scab',
        'pest_attack': 'Use targeted insecticides for codling moths'
    },
    'Orange': {
        'low_yield': 'Improve soil fertility and irrigation',
        'disease': 'Apply fungicides for citrus canker',
        'pest_attack': 'Use targeted insecticides for leafminers'
    },
    'Papaya': {
        'low_yield': 'Ensure proper nutrient management and spacing',
        'disease': 'Apply fungicides for papaya ringspot',
        'pest_attack': 'Use targeted insecticides for mealybugs'
    },
    'Coconut': {
        'low_yield': 'Improve soil fertility and water management',
        'disease': 'Apply fungicides for bud rot',
        'pest_attack': 'Use targeted insecticides for coconut mites'
    },
    'Cotton': {
        'low_yield': 'Ensure proper spacing and nutrient management',
        'disease': 'Apply fungicides for leaf spot',
        'pest_attack': 'Use integrated pest management for bollworms'
    },
    'Jute': {
        'low_yield': 'Improve soil fertility and water management',
        'disease': 'Apply fungicides for stem rot',
        'pest_attack': 'Use targeted insecticides for semiloopers'
    },
    'Coffee': {
        'low_yield': 'Ensure proper shade management and nutrient balance',
        'disease': 'Apply fungicides for coffee leaf rust',
        'pest_attack': 'Use targeted insecticides for berry borers'
    }
}

# ================= Routes ===================

@app.route('/')
def home():
    return render_template('index.html')

# ---------- USER REGISTRATION ----------
@app.route('/user_registration', methods=['GET', 'POST'])
def user_registration():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        
        if password != confirm_password:
            flash('❌ Passwords do not match', 'error')
            return redirect(url_for('user_registration'))
        
        conn = get_db_connection()
        cursor = conn.cursor()
        
        try:
            cursor.execute('INSERT INTO users (username, password) VALUES (?, ?)', 
                         (username, password))
            conn.commit()
            flash('✅ Registration successful! Please log in.', 'success')
            return redirect(url_for('user_login'))
        except sqlite3.IntegrityError:
            flash('⚠️ User already exists', 'error')
            return redirect(url_for('user_registration'))
        finally:
            conn.close()
    
    return render_template('user_registration.html')

# ---------- USER LOGIN ----------
@app.route('/user_login', methods=['GET', 'POST'])
def user_login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT id, username, password FROM users WHERE username = ?', (username,))
        user = cursor.fetchone()
        conn.close()
        
        if user and user['password'] == password:
            session['user_id'] = user['id']
            session['username'] = user['username']
            flash('✅ Successfully logged in', 'success')
            return redirect(url_for('index'))
        else:
            flash('❌ Invalid username or password', 'error')
            return redirect(url_for('user_login'))
    
    return render_template('user_login.html')

# ---------- HOME PAGE ----------
@app.route('/index')
def index():
    if 'username' in session:
        return render_template('index.html')
    else:
        flash('⚠️ You need to log in first', 'error')
        return redirect(url_for('user_login'))

# ---------- PREDICTION (AJAX) ----------
@app.route('/predict_ajax', methods=['POST'])
def predict_ajax():
    try:
        # Get form data
        data = [
            float(request.form['Nitrogen']),
            float(request.form['Phosphorus']),
            float(request.form['Potassium']),
            float(request.form['Temperature']),
            float(request.form['Humidity']),
            float(request.form['pH_Value']),
            float(request.form['Rainfall']),
            float(request.form['Yield'])
        ]

        # Scale and reshape for LSTM
        data_scaled = scaler.transform([data])
        data_reshaped = np.reshape(data_scaled, (1, 1, len(data)))

        # Predict crop using LSTM
        crop_prediction = model.predict(data_reshaped)
        predicted_crop_class = np.argmax(crop_prediction)
        crop_name = reverse_crop_mapping.get(predicted_crop_class, "Unknown Crop")

        # Calculate yield prediction based on all features (simple algorithm)
        yield_prediction = calculate_yield_prediction(data)
        
        # Get fertilizer recommendations
        fertilizer_rec = fertilizer_recommendations.get(crop_name, 
            {'N': 'Custom recommendation needed', 
             'P': 'Custom recommendation needed',
             'K': 'Custom recommendation needed',
             'pesticides': 'Consult local agronomist'})

        # Get remedies
        remedy = remedies.get(crop_name, 
            {'low_yield': 'Consult agricultural extension services',
             'disease': 'Seek expert advice',
             'pest_attack': 'Use integrated pest management'})

        # Get weather data for the location
        location = request.form.get('location', 'New York')
        weather_data = get_weather_data(location)

        # Store prediction in database
        if 'user_id' in session:
            conn = get_db_connection()
            cursor = conn.cursor()
            
            # Convert weather data to JSON string for storage
            weather_json = str(weather_data)
            fertilizer_json = str(fertilizer_rec)
            remedy_json = str(remedy)
            
            cursor.execute('''
                INSERT INTO predictions 
                (user_id, crop_name, nitrogen, phosphorus, potassium, temperature, 
                 humidity, ph_value, rainfall, yield_prediction, location, 
                 weather_data, fertilizer_recommendation, remedies)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                session['user_id'], crop_name, data[0], data[1], data[2], data[3], 
                data[4], data[5], data[6], yield_prediction, location, 
                weather_json, fertilizer_json, remedy_json
            ))
            
            conn.commit()
            conn.close()

        return jsonify({
            'success': True,
            'crop': crop_name,
            'yield': yield_prediction,
            'fertilizer': fertilizer_rec,
            'remedy': remedy,
            'weather': weather_data
        })

    except ValueError as ve:
        return jsonify({'success': False, 'error': f'Invalid input value: {str(ve)}'})
    except Exception as e:
        return jsonify({'success': False, 'error': f'An error occurred: {str(e)}'})

# ---------- VIEW PREDICTIONS ----------
@app.route('/view_predictions')
def view_predictions():
    if 'username' not in session:
        flash('⚠️ You need to log in first', 'error')
        return redirect(url_for('user_login'))
    
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        SELECT p.*, u.username 
        FROM predictions p 
        JOIN users u ON p.user_id = u.id 
        WHERE p.user_id = ? 
        ORDER BY p.created_at DESC
    ''', (session['user_id'],))
    
    predictions = cursor.fetchall()
    conn.close()
    
    # Convert to list of dictionaries for easier template rendering
    predictions_list = []
    for pred in predictions:
        predictions_list.append({
            'id': pred['id'],
            'crop_name': pred['crop_name'],
            'nitrogen': pred['nitrogen'],
            'phosphorus': pred['phosphorus'],
            'potassium': pred['potassium'],
            'temperature': pred['temperature'],
            'humidity': pred['humidity'],
            'ph_value': pred['ph_value'],
            'rainfall': pred['rainfall'],
            'yield_prediction': pred['yield_prediction'],
            'location': pred['location'],
            'weather_data': eval(pred['weather_data']) if pred['weather_data'] else {},
            'fertilizer_recommendation': eval(pred['fertilizer_recommendation']) if pred['fertilizer_recommendation'] else {},
            'remedies': eval(pred['remedies']) if pred['remedies'] else {},
            'created_at': pred['created_at'],
            'username': pred['username']
        })
    
    return render_template('view_predictions.html', predictions=predictions_list)

# ---------- DELETE PREDICTION ----------
@app.route('/delete_prediction/<int:prediction_id>', methods=['POST'])
def delete_prediction(prediction_id):
    if 'username' not in session:
        flash('⚠️ You need to log in first', 'error')
        return redirect(url_for('user_login'))
    
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('DELETE FROM predictions WHERE id = ? AND user_id = ?', 
                  (prediction_id, session['user_id']))
    conn.commit()
    conn.close()
    
    flash('✅ Prediction deleted successfully', 'success')
    return redirect(url_for('view_predictions'))

# Function to calculate yield prediction based on input features
def calculate_yield_prediction(features):
    # Extract individual features
    nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall, expected_yield = features
    
    # Simple yield prediction algorithm (placeholder)
    # In a real application, you would use a trained machine learning model
    base_yield = 2000  # Base yield in kg/ha
    
    # Adjust yield based on nutrient levels
    nutrient_factor = (nitrogen * 0.5 + phosphorus * 0.3 + potassium * 0.2) / 100
    
    # Adjust yield based on environmental factors
    temp_factor = 1.0
    if temperature < 15:
        temp_factor = 0.7
    elif temperature > 35:
        temp_factor = 0.8
    elif 20 <= temperature <= 30:
        temp_factor = 1.1
    
    humidity_factor = 1.0
    if humidity < 40:
        humidity_factor = 0.8
    elif humidity > 80:
        humidity_factor = 0.9
    elif 50 <= humidity <= 70:
        humidity_factor = 1.05
    
    ph_factor = 1.0
    if ph < 5.5:
        ph_factor = 0.8
    elif ph > 7.5:
        ph_factor = 0.85
    elif 6.0 <= ph <= 7.0:
        ph_factor = 1.1
    
    rainfall_factor = 1.0
    if rainfall < 500:
        rainfall_factor = 0.7
    elif rainfall > 1500:
        rainfall_factor = 0.8
    elif 800 <= rainfall <= 1200:
        rainfall_factor = 1.15
    
    # Calculate predicted yield
    predicted_yield = base_yield * (1 + nutrient_factor * 0.3) * temp_factor * humidity_factor * ph_factor * rainfall_factor
    
    # Add some randomness to make it more realistic
    predicted_yield = predicted_yield * (0.9 + 0.2 * np.random.random())
    
    return round(predicted_yield, 2)

# ---------- WEATHER DATA FETCHING ----------
@app.route('/get_weather')
def get_weather():  # This is the route function
    location = request.args.get('location', 'New York')
    
    try:
        params = {
            'q': location,
            'appid': WEATHER_API_KEY,
            'units': 'metric'
        }
        
        response = requests.get(WEATHER_API_URL, params=params, timeout=10)
        data = response.json()
        
        if response.status_code == 200 and data.get('cod') == 200:
            return {
                'location': data['name'],
                'temperature': data['main']['temp'],
                'humidity': data['main']['humidity'],
                'description': data['weather'][0]['description'].capitalize(),
                'wind_speed': data['wind']['speed'],
                'pressure': data['main']['pressure'],
                'visibility': data.get('visibility', 'N/A'),
                'clouds': data['clouds']['all']
            }
        else:
            return {'error': 'Location not found'}
    except Exception as e:
        return {'error': str(e)}

# New function to get weather data with location parameter
def get_weather_data(location):
    try:
        params = {
            'q': location,
            'appid': WEATHER_API_KEY,
            'units': 'metric'
        }
        
        response = requests.get(WEATHER_API_URL, params=params, timeout=10)
        data = response.json()
        
        if response.status_code == 200 and data.get('cod') == 200:
            return {
                'location': data['name'],
                'temperature': data['main']['temp'],
                'humidity': data['main']['humidity'],
                'description': data['weather'][0]['description'].capitalize(),
                'wind_speed': data['wind']['speed'],
                'pressure': data['main']['pressure'],
                'visibility': data.get('visibility', 'N/A'),
                'clouds': data['clouds']['all']
            }
        else:
            return {'error': 'Location not found'}
    except Exception as e:
        return {'error': str(e)}

# ---------- VOICE RECOGNITION ROUTE ----------
@app.route('/voice_recognition', methods=['POST'])
def voice_recognition():
    try:
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'})
            
        audio_file = request.files['audio']
        r = sr.Recognizer()
        
        with sr.AudioFile(audio_file) as source:
            audio_data = r.record(source)
            text = r.recognize_google(audio_data, language=request.form.get('language', 'en-US'))
        
        return jsonify({'text': text})
    except Exception as e:
        return jsonify({'error': str(e)})

# ---------- SPEECH OUTPUT ROUTE ----------
@app.route('/speak_prediction', methods=['POST'])
def speak_prediction():
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        # Create speech audio
        tts = gTTS(text=text, lang='en')
        audio_file = f"prediction_{int(time.time())}.mp3"
        tts.save(audio_file)
        
        # Return the audio file path (in a real app, you might stream this)
        return jsonify({'success': True, 'audio_file': audio_file})
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

# ---------- LOGOUT ----------
@app.route('/logout')
def logout():
    session.pop('username', None)
    session.pop('user_id', None)
    flash('👋 You have been logged out', 'info')
    return redirect(url_for('home'))

# ---------- RUN APP ----------
if __name__ == "__main__":
    app.run(debug=True, port=5002)