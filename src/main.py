from data_ingestion import load_data
from preprocessing import clean_data, transform_data
from model_training import train_and_save

def run_pipeline():
    print("--- Starting ML Pipeline ---")
    
    # 1. Ingestion
    data = load_data('../data/dataset.csv')
    print("Data loaded...")
    
    # 2. Preprocessing
    cleaned_data = clean_data(data)
    (X_train, X_test, y_train, y_test), features = transform_data(cleaned_data)
    print("Preprocessing complete...")
    
    # 3. Training & Saving
    train_and_save(X_train, y_train, X_test, y_test, features)
    
    print("--- Pipeline Finished Successfully ---")

if __name__ == "__main__":
    run_pipeline()
