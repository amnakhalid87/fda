import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

def clean_data(df):
    # Basic Cleaning
    df = df.drop(columns=['patient_weight_kg'])
    df['patient_age_years'] = df['patient_age_years'].fillna(df['patient_age_years'].median())
    
    # Unknown values handling
    df = df.replace('Unknown', np.nan).dropna()
    
    # Removing Outliers
    df = df[df['num_drugs'] < 100]
    df = df[df['num_reactions'] < 50]
    return df

def transform_data(df):
    # Target Mapping
    df['serious'] = df['serious'].map({'Yes': 1, 'No': 0})
    
    # Encoding
    le = LabelEncoder()
    categorical_cols = ['patient_sex', 'drug_route', 'pharm_class']
    for col in categorical_cols:
        df[col] = le.fit_transform(df[col].astype(str))
    
    # Splitting
    X = df.drop('serious', axis=1)
    y = df['serious']
    return train_test_split(X, y, test_size=0.2, random_state=42), X.columns.tolist()
