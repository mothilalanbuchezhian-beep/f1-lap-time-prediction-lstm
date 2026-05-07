import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

np.random.seed(42)

def generate_fake_f1_data(num_laps=100):
    data = []
    tire_age = 0
    compound = 1  # 0: Soft, 1: Medium, 2: Hard
    pit_next = 0
    
    for lap in range(num_laps):
        if tire_age > 20 or (np.random.rand() < 0.05 and tire_age > 10):
            pit_next = 1
            tire_age = 0
            compound = np.random.choice([0, 1, 2])
        else:
            pit_next = 0

        lap_time = 90 + tire_age * 0.4 + compound * 1.5 + np.random.normal(0, 0.5)
        opponent_time = 90 + np.random.normal(0, 1.0)
        gap_to_opponent = lap_time - opponent_time

        data.append([lap_time, tire_age, compound, opponent_time, gap_to_opponent, pit_next])
        tire_age += 1

    columns = ['Lap_Time', 'Tire_Age', 'Tire_Compound', 'Opponent_Lap_Time', 'Gap_to_Opponent', 'Pit_Stop_Next_Lap']
    return pd.DataFrame(data, columns=columns)

df = generate_fake_f1_data(100)

# Convert seconds to MM:SS.sss format
def seconds_to_time_str(seconds):
    minutes = int(seconds // 60)
    sec = seconds % 60
    return f"{minutes}:{sec:06.3f}"  # Three decimal places, properly padded

# Apply conversion to Lap_Time and Opponent_Lap_Time
df['Lap_Time_Str'] = df['Lap_Time'].apply(seconds_to_time_str)
df['Opponent_Lap_Time_Str'] = df['Opponent_Lap_Time'].apply(seconds_to_time_str)

# Save the DataFrame to a CSV file
df.to_csv("generated_f1_data.csv", index=False)

# Show the first few rows with Tire_Age and Gap_to_Opponent
print(df[['Lap_Time_Str', 'Tire_Age', 'Gap_to_Opponent', 'Opponent_Lap_Time_Str']].head(25))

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

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.layers import Input

model = Sequential()
model.add(Input(shape=(X.shape[1], X.shape[2])))
model.add(LSTM(64, return_sequences=False))

model.add(Dropout(0.2))
model.add(Dense(1, activation='sigmoid'))

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

model.fit(X_train, y_train, epochs=20, batch_size=16, validation_data=(X_test, y_test))


y_pred = model.predict(X_test)
predicted_classes = (y_pred > 0.5).astype(int)

from sklearn.metrics import classification_report
print(classification_report(y_test, predicted_classes))



