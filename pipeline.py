import os
import pandas as pd
from preprocess import preprocess_data
from train_model import train_and_evaluate_models
from predict import generate_predictions

def run_pipeline():
    print("Starting Automated Sales Forecasting Pipeline...\n")

    #Load dataset from data folder
    data_path = os.path.join("data", "supermarket_sales.csv")
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}")
        return

    print("Loading dataset...")
    df = pd.read_csv(data_path)

    print("Columns in dataset:", df.columns.tolist())

    #Preprocess data
    print("Preprocessing data...\n")
    df_processed = preprocess_data(df)

    #Train & evaluate models
    print("Training and evaluating models...\n")
    evaluation_results = train_and_evaluate_models(df_processed)

    #Pick best model based on R² score
    best_model_name = max(evaluation_results, key=lambda x: evaluation_results[x]['R2'])
    best_model_path = os.path.join("models", f"{best_model_name}.pkl")
    print(f"Best model: {best_model_name} (R² = {evaluation_results[best_model_name]['R2']:.4f})\n")

    #Generate predictions using best model
    print("Generating predictions...\n")
    output_path = "predictions.csv"
    generate_predictions(best_model_path, df_processed, output_path)

    print("!!✅ Pipeline completed successfully !!!\n")
    print(f"Predictions saved to: {output_path}\n")
    print(f"All models saved in 'models/' folder\n")

if __name__ == "__main__":
    run_pipeline()

