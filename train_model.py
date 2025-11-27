import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib
import numpy as np

def train_and_evaluate_models(df, models_dir="models"):
    """
    Train multiple regression models, evaluate them, and save models
    Target column: 'Revenue'
    """
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    
    target = 'Revenue'
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found in dataframe columns: {df.columns.tolist()}")
    
    features = df.columns.drop(target)
    X = df[features]
    y = df[target]
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Define regression models
    models = {
        "linear_regression": LinearRegression(),
        "decision_tree": DecisionTreeRegressor(random_state=42),
        "random_forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "gradient_boost": GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    evaluation_results = {}
    
    for name, model in models.items():
        # Train
        model.fit(X_train, y_train)
        model_path = os.path.join(models_dir, f"{name}.pkl")
        joblib.dump(model, model_path)
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Evaluate
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        
        evaluation_results[name] = {
            "R2": r2,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse
        }
        
        print(f"\n✅ {name} trained and saved to {model_path}")
        print(f"Metrics: R2={r2:.4f}, MAE={mae:.4f}, MSE={mse:.4f}, RMSE={rmse:.4f}")
    
    print("\n All models trained and evaluated successfully!")
    return evaluation_results
