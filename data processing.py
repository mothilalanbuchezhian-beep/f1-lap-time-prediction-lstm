import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def prepare_sequences(df, time_steps=5):
    features = df[['Lap_Time', 'Tire_Age', 'Tire_Compound', 'Opponent_Lap_Time', 'Gap_to_Opponent']].values
    target = df['Pit_Stop_Next_Lap'].values

    # Normalize features
    scaler = StandardScaler()
    features = scaler.fit_transform(features)

    X, y = [], []
    for i in range(len(df) - time_steps):
        X.append(features[i:i+time_steps])
        y.append(target[i+time_steps])
    
    return np.array(X), np.array(y)

df = pd.read_csv("generated_f1_data.csv")
X, y = prepare_sequences(df)
print("Input shape:", X.shape)  # e.g., (95, 5, 5)
