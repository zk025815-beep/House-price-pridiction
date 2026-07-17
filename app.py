import os
import sqlite3
from datetime import datetime
from functools import wraps
from flask import Flask, render_template, request, redirect, url_for, session, flash, g, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
import joblib
import pandas as pd
import numpy as np

# Import our model training script for automatic model generation
import train_model

app = Flask(__name__)
app.secret_key = 'house_price_prediction_secret_key' # For learning and development purposes
DATABASE = 'database.db'
MODEL_PATH = 'model.pkl'

# Fallback: Auto-train model if it doesn't exist
if not os.path.exists(MODEL_PATH):
    print("Pre-trained model not found. Automatically training Linear Regression model...")
    train_model.train_model()

# Load the trained model
model = joblib.load(MODEL_PATH)

# --- Database Helper Functions ---

def get_db():
    """
    Open a new database connection if there is none yet for the current application context.
    """
    db = getattr(g, '_database', None)
    if db is None:
        db = g._database = sqlite3.connect(DATABASE)
        db.row_factory = sqlite3.Row
    return db

@app.teardown_appcontext
def close_connection(exception):
    """
    Ensure the database connection is closed when the application context is destroyed.
    """
    db = getattr(g, '_database', None)
    if db is not None:
        db.close()

def init_db():
    """
    Initializes the SQLite tables if they do not exist.
    """
    with app.app_context():
        db = get_db()
        cursor = db.cursor()
        
        # Create users table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL
            )
        ''')
        
        # Create prediction_history table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                area REAL NOT NULL,
                bedrooms INTEGER NOT NULL,
                bathrooms INTEGER NOT NULL,
                floors INTEGER NOT NULL,
                age REAL NOT NULL,
                predicted_price REAL NOT NULL,
                prediction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')
        db.commit()

# Run database initialization
init_db()

# --- Authentication Decorator ---

def login_required(f):
    """
    Decorator to protect routes that require user authentication.
    """
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# --- Routes ---

@app.route('/')
def home():
    """
    Render public landing / home page.
    """
    return render_template('home.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    """
    Handle user registration.
    """
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
        
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        confirm_password = request.form.get('confirm_password', '').strip()
        
        if not username or not password:
            flash('Username and password are required.', 'danger')
            return render_template('register.html')
            
        if password != confirm_password:
            flash('Passwords do not match.', 'danger')
            return render_template('register.html')
            
        db = get_db()
        cursor = db.cursor()
        
        # Check if user already exists
        cursor.execute('SELECT id FROM users WHERE username = ?', (username,))
        if cursor.fetchone():
            flash('Username already exists. Please choose another.', 'danger')
            return render_template('register.html')
            
        try:
            # Hash password using secure helper
            hashed_pw = generate_password_hash(password)
            cursor.execute('INSERT INTO users (username, password) VALUES (?, ?)', (username, hashed_pw))
            db.commit()
            flash('Registration successful! Please log in.', 'success')
            return redirect(url_for('login'))
        except Exception as e:
            db.rollback()
            flash(f"Error during registration: {str(e)}", 'danger')
            
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    """
    Handle user login.
    """
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
        
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        
        if not username or not password:
            flash('Username and password are required.', 'danger')
            return render_template('login.html')
            
        db = get_db()
        cursor = db.cursor()
        cursor.execute('SELECT * FROM users WHERE username = ?', (username,))
        user = cursor.fetchone()
        
        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            flash(f"Welcome back, {user['username']}!", 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password.', 'danger')
            
    return render_template('login.html')

@app.route('/logout')
def logout():
    """
    Clear session and log user out.
    """
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('home'))

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    """
    Calculate price prediction based on user features.
    """
    prediction = None
    inputs = {}
    
    if request.method == 'POST':
        try:
            area = float(request.form.get('area', 0))
            bedrooms = int(request.form.get('bedrooms', 0))
            bathrooms = float(request.form.get('bathrooms', 0))
            floors = int(request.form.get('floors', 0))
            age = float(request.form.get('age', 0))
            
            inputs = {
                'area': area,
                'bedrooms': bedrooms,
                'bathrooms': bathrooms,
                'floors': floors,
                'age': age
            }
            
            # Predict using loaded model (wrapped in DataFrame to match trained feature names)
            input_features = pd.DataFrame(
                [[area, bedrooms, bathrooms, floors, age]],
                columns=['Area', 'Bedrooms', 'Bathrooms', 'Floors', 'Age']
            )
            predicted_price = model.predict(input_features)[0]
            
            # Clip negative predictions to reasonable baseline
            predicted_price = float(np.round(predicted_price, 2))
            if predicted_price < 0:
                predicted_price = 0.0
                
            prediction = predicted_price
            
            # Log prediction to prediction_history SQLite table
            db = get_db()
            cursor = db.cursor()
            cursor.execute('''
                INSERT INTO prediction_history (user_id, area, bedrooms, bathrooms, floors, age, predicted_price)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (session['user_id'], area, bedrooms, bathrooms, floors, age, predicted_price))
            db.commit()
            
            flash('Prediction calculated and saved to history!', 'success')
            
        except Exception as e:
            flash(f"Error generating prediction: {str(e)}", 'danger')
            
    return render_template('predict.html', prediction=prediction, inputs=inputs)

@app.route('/history')
@login_required
def history():
    """
    Fetch and display all prediction history for the current user.
    """
    db = get_db()
    cursor = db.cursor()
    rows = cursor.execute('''
        SELECT area, bedrooms, bathrooms, floors, age, predicted_price, prediction_date
        FROM prediction_history
        WHERE user_id = ?
        ORDER BY prediction_date DESC
    ''', (session['user_id'],)).fetchall()
    
    # Format database timestamp for display
    predictions = []
    for r in rows:
        formatted_date = ''
        if r['prediction_date']:
            try:
                # SQLite TIMESTAMP handles formatting. Check format
                # Usually standard ISO format: 'YYYY-MM-DD HH:MM:SS'
                dt = datetime.strptime(r['prediction_date'], '%Y-%m-%d %H:%M:%S')
                formatted_date = dt.strftime('%b %d, %Y %I:%M %p')
            except ValueError:
                # Fallback if SQLite returns timestamp in different format
                formatted_date = r['prediction_date']
                
        predictions.append({
            'area': r['area'],
            'bedrooms': r['bedrooms'],
            'bathrooms': r['bathrooms'],
            'floors': r['floors'],
            'age': r['age'],
            'predicted_price': r['predicted_price'],
            'date': formatted_date
        })
        
    return render_template('history.html', predictions=predictions)

@app.route('/dashboard')
@login_required
def dashboard():
    """
    Collect metrics and compile Chart.js visual arrays for user's dashboard.
    """
    db = get_db()
    cursor = db.cursor()
    user_id = session['user_id']
    
    # 1. Total Predictions
    cursor.execute('SELECT COUNT(*) FROM prediction_history WHERE user_id = ?', (user_id,))
    total_predictions = cursor.fetchone()[0]
    
    # 2. Average Price
    cursor.execute('SELECT AVG(predicted_price) FROM prediction_history WHERE user_id = ?', (user_id,))
    avg_price = cursor.fetchone()[0]
    avg_price = round(avg_price, 2) if avg_price is not None else 0.0
    
    # 3. Latest Prediction Specs
    cursor.execute('''
        SELECT area, bedrooms, bathrooms, floors, age, predicted_price, prediction_date
        FROM prediction_history
        WHERE user_id = ?
        ORDER BY prediction_date DESC LIMIT 1
    ''', (user_id,))
    latest_row = cursor.fetchone()
    
    latest_prediction = None
    if latest_row:
        formatted_date = ''
        if latest_row['prediction_date']:
            try:
                dt = datetime.strptime(latest_row['prediction_date'], '%Y-%m-%d %H:%M:%S')
                formatted_date = dt.strftime('%b %d, %Y %I:%M %p')
            except ValueError:
                formatted_date = latest_row['prediction_date']
                
        latest_prediction = {
            'area': latest_row['area'],
            'bedrooms': latest_row['bedrooms'],
            'bathrooms': latest_row['bathrooms'],
            'floors': latest_row['floors'],
            'age': latest_row['age'],
            'predicted_price': latest_row['predicted_price'],
            'date': formatted_date
        }
        
    # 4. Chart Data Configuration
    # We load history in ascending order to plot left-to-right trends
    cursor.execute('''
        SELECT predicted_price, prediction_date
        FROM prediction_history
        WHERE user_id = ?
        ORDER BY prediction_date ASC
    ''', (user_id,))
    history_rows = cursor.fetchall()
    
    bar_chart_labels = []
    bar_chart_data = []
    
    low_count = 0
    medium_count = 0
    high_count = 0
    
    for r in history_rows:
        price = r['predicted_price']
        
        # Sort pricing ranges for the pie chart
        if price < 150000:
            low_count += 1
        elif price <= 350000:
            medium_count += 1
        else:
            high_count += 1
            
        # Parse timestamp for simple x-axis bar chart display
        if r['prediction_date']:
            try:
                dt = datetime.strptime(r['prediction_date'], '%Y-%m-%d %H:%M:%S')
                label = dt.strftime('%m/%d %H:%M')
            except ValueError:
                label = r['prediction_date']
        else:
            label = 'N/A'
            
        bar_chart_labels.append(label)
        bar_chart_data.append(price)
        
    # Restrict bar graph trend line to the most recent 10 records for UI legibility
    chart_data = {
        'bar_labels': bar_chart_labels[-10:],
        'bar_data': bar_chart_data[-10:],
        'pie_data': [low_count, medium_count, high_count]
    }
    
    return render_template(
        'dashboard.html',
        total_predictions=total_predictions,
        avg_price=avg_price,
        latest_prediction=latest_prediction,
        chart_data=chart_data
    )

if __name__ == '__main__':
    app.run(debug=True, port=5000)
