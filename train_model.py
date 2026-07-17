import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib

def generate_synthetic_data(file_path):
    """
    Generates a synthetic dataset of house prices based on realistic features.
    """
    print("Generating synthetic housing dataset...")
    # Set seed for reproducibility
    np.random.seed(42)
    n_samples = 500
    
    # Generate features
    area = np.random.randint(800, 5000, size=n_samples) # Square feet
    bedrooms = np.random.randint(1, 6, size=n_samples)    # 1 to 5 bedrooms
    
    # Bathrooms are typically correlated with Bedrooms
    bathrooms = []
    for br in bedrooms:
        if br == 1:
            bathrooms.append(1.0)
        elif br == 2:
            bathrooms.append(np.random.choice([1.0, 1.5, 2.0]))
        else:
            bathrooms.append(np.random.choice([2.0, 2.5, 3.0, 3.5, 4.0]))
    bathrooms = np.array(bathrooms)
    
    # Floors: 1 to 3
    floors = np.random.randint(1, 4, size=n_samples)
    
    # Age of the house: 0 to 50 years
    age = np.random.randint(0, 51, size=n_samples)
    
    # Price logic: Base price $50,000 + area*$150 + bedrooms*$25,000 + bathrooms*$15,000 + floors*$12,000 - age*$1,200 + random noise
    base_price = 50000
    noise = np.random.normal(0, 15000, size=n_samples)
    
    price = (
        base_price
        + area * 150
        + bedrooms * 25000
        + bathrooms * 15000
        + floors * 12000
        - age * 1200
        + noise
    )
    
    # Round price to nearest hundred
    price = np.round(price, -2)
    
    # Ensure no prices are below a reasonable floor
    price = np.clip(price, 50000, None)
    
    df = pd.DataFrame({
        'Area': area,
        'Bedrooms': bedrooms,
        'Bathrooms': bathrooms,
        'Floors': floors,
        'Age': age,
        'Price': price
    })
    
    # Ensure dataset folder exists
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    df.to_csv(file_path, index=False)
    print(f"Dataset generated and saved to {file_path}")
    return df

def train_model():
    dataset_path = os.path.join('dataset', 'housing.csv')
    model_path = 'model.pkl'
    
    # Generate dataset if it does not exist
    if not os.path.exists(dataset_path):
        df = generate_synthetic_data(dataset_path)
    else:
        print(f"Loading existing dataset from {dataset_path}...")
        df = pd.read_csv(dataset_path)
    
    # Handle/Clean missing values if any
    print("Checking for missing values...")
    missing_counts = df.isnull().sum()
    print("Missing values per column:\n", missing_counts)
    if missing_counts.sum() > 0:
        print("Cleaning missing values...")
        df = df.dropna()
        
    # Split data into features and target
    X = df[['Area', 'Bedrooms', 'Bathrooms', 'Floors', 'Age']]
    y = df['Price']
    
    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Testing set size: {X_test.shape[0]}")
    
    # Train Linear Regression model
    print("Training Linear Regression model...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mae = np.mean(np.abs(y_test - y_pred))
    
    print("\nModel Evaluation Results:")
    print(f"R-squared Score (R2): {r2:.4f}")
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"Mean Absolute Error (MAE): {mae:.2f}")
    
    print("\nModel Coefficients:")
    for feature, coef in zip(X.columns, model.coef_):
        print(f"  {feature}: {coef:.2f}")
    print(f"  Intercept: {model.intercept_:.2f}")
    
    # Save the model
    joblib.dump(model, model_path)
    print(f"\nTrained model successfully saved to {model_path}")

if __name__ == "__main__":
    train_model()
