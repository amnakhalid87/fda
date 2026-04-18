import pandas as pd

def load_data(file_path):
    df = pd.read_csv(file_path)
    selected_columns = [
        'serious', 'num_reactions', 'patient_age_years', 
        'patient_sex', 'num_drugs', 'drug_route', 
        'pharm_class', 'patient_weight_kg'
    ]
    return df[selected_columns]
