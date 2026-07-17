# House Price Prediction Web Application

A clean, beginner-friendly, and modern machine learning web application built using Python, Flask, SQLite, and Scikit-learn. The application allows users to register, log in, predict house values using an interactive form powered by a trained Linear Regression model, view their calculation history, and analyze price trends via visual dashboards.

---

## Features

### 🔐 User Authentication
- Secure registration and login.
- Password hashing utilizing Python's `werkzeug.security` (PBKDF2 with SHA256).
- Protected pages via a custom routing decorator (`@login_required`).

### 🏠 Interactive Estimator
- Predict house values by providing key features:
  - Area (Square Feet)
  - Bedrooms
  - Bathrooms
  - Floors
  - House Age
- Dynamic calculation output cards styled with custom entrance animations.

### 📊 Analytics Dashboard & Charts
- High-level KPIs: **Total Predictions**, **Average Predicted Price**, and **Latest Prediction specs**.
- Dual Chart.js graphics:
  - **Bar Chart**: Trend visualization displaying up to the last 10 calculations.
  - **Pie Chart**: Distribution analysis across price ranges: Low (<$150k), Medium ($150k-$350k), and High (>$350k).

### 🗄️ Prediction History
- All calculation outputs are saved in a local SQLite database table (`prediction_history`).
- Table views detailing house features, predicted price, and timestamp, user-scoped for privacy.

---

## Technologies Used

- **Backend**: Python 3, Flask (Web Server), SQLite3 (Database)
- **Machine Learning**: Scikit-learn (Linear Regression model), Pandas & NumPy (Data Processing), Joblib (Model Serialization)
- **Frontend**: HTML5, CSS3, Bootstrap 5 (Responsive Layouts), Chart.js (Charts & Graphs), Bootstrap Icons

---

## Folder Structure

```text
house-price-prediction/
│
├── app.py                   # Main Flask application (routing, authentication & predictions)
├── train_model.py           # Machine learning training pipeline & synthetic data generator
├── model.pkl                # Serialized trained scikit-learn Linear Regression model
├── requirements.txt         # Project package dependencies
├── database.db              # SQLite Database file (auto-generated on app startup)
├── dataset/
│   └── housing.csv          # CSV housing dataset used to train the ML model
├── static/
│   ├── css/
│   │   └── style.css        # Premium custom stylesheet (dark mode & glassmorphism)
│   ├── js/                  # Directory for custom javascript assets
│   └── images/              # Directory for static images
├── templates/
│   ├── layout.html          # Base layout template containing HTML shell, navbar & footer
│   ├── home.html            # Landing / welcome home page
│   ├── login.html           # Glassmorphic user login interface
│   ├── register.html        # User registration interface
│   ├── dashboard.html       # Analytics dashboard with Chart.js configurations
│   ├── predict.html         # Interactive inputs predictor form
│   └── history.html         # Logged outputs table
├── README.md                # Project documentation
└── .gitignore               # Git untracked pattern file
```

---

## Installation & Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/house-price-prediction.git
cd house-price-prediction
```

### 2. Set Up a Virtual Environment (Optional but Recommended)
```bash
python -m venv venv
# Activate on Windows:
venv\Scripts\activate
# Activate on macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the ML Model (Optional)
The Flask server automatically generates the dataset and trains the model if it detects `model.pkl` is missing. However, you can manually trigger the training script:
```bash
python train_model.py
```
This trains a Linear Regression model, outputs performance metrics (R², MSE, MAE), and generates:
- `dataset/housing.csv`
- `model.pkl`

### 5. Run the Web Application
```bash
python app.py
```
The application will start running at `http://127.0.0.1:5000/`. Open it in your web browser.

---

## Future Improvements

1. **Advance ML Models**: Replace basic Linear Regression with Random Forest or XGBoost models to account for non-linear relationships.
2. **Enhanced Features**: Include additional parameters like Zip/Postal Code (location), school ratings, and renovation years for enhanced prediction accuracy.
3. **Password Recovery**: Set up email verification or password reset flows using Flask-Mail.
4. **Export Options**: Allow users to download prediction reports or histories in PDF or Excel formats.

## Screenshots

### Login Page

![Login](screenshots/Login_Page.png)

### Dashboard

![Dashboard](screenshots/dashboard.png)

### Prediction Form

![Prediction](screenshots/prediction-form.png)

### Prediction Result

![Result](screenshots/prediction-result.png)