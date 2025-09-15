import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_and_clean_data(path):
    df = pd.read_csv(path)

    # Mã hóa nếu có cột
    df = encode_data(df, 'status', 'status_encoded')
    df = encode_data(df, 'gender', 'gender_encoded')
    df = encode_data(df, 'state', 'state_encoded')
    df = encode_data(df, 'specialty', 'specialty_encoded')
    
    return df

def encode_data(df, column_name, new_col_name):
    if column_name in df.columns:
        le = LabelEncoder()
        df[new_col_name] = le.fit_transform(df[column_name])
    return df

def normalize_data(df, columns):
    df_normalized = df.copy()
    params = {}
    for col in columns:
        mean = df[col].mean()
        std = df[col].std()
        df_normalized[col] = (df[col] - mean) / std
        params[col] = {'mean': mean, 'std': std}
    return df_normalized, params

def denormalize_data(df, params):
    df_denormalized = df.copy()
    for col, param in params.items():
        df_denormalized[col] = df[col] * param['std'] + param['mean']
    return df_denormalized