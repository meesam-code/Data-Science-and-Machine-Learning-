import pandas as pd
import joblib

def generate_predictions(model_path, df, output_path='predictions.csv'):
    """
    Generate predictions using the given trained model
    """
    model = joblib.load(model_path)
    
    target = 'Revenue' 
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found in dataframe columns: {df.columns.tolist()}")

    features = df.columns.drop(target)
    X = df[features]
    
    df['Predicted_Revenue'] = model.predict(X)
    
    df.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")
