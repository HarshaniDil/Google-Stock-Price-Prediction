import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings

warnings.filterwarnings('ignore')

# 1. DATA COLLECTION
print("Collecting Google stock data...")
data = yf.download('GOOG', start='2010-01-01', end='2025-11-24')

# 2. DATA PREPROCESSING
print("Preprocessing data...")

# Handle missing values using forward fill
data = data.ffill()

# Use closing price for prediction
df = data[['Close']].copy()
print(f"Total data points: {len(df)}")

# Split data: 80% training, 20% testing
train_size = int(len(df) * 0.8)
train_data = df.iloc[:train_size]
test_data = df.iloc[train_size:]

print(f"Training data: {len(train_data)} days")
print(f"Testing data: {len(test_data)} days")

# Scale the data to range [0, 1]
scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(train_data)
test_scaled = scaler.transform(test_data)


# 3. CREATE SEQUENCES (SLIDING WINDOW APPROACH)
def create_sequences(data, sequence_length=60):
    """
    Create input-output pairs using sliding window
    sequence_length: number of past days to use for prediction
    """
    X, y = [], []
    for i in range(sequence_length, len(data)):
        X.append(data[i - sequence_length:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)


# Use 60 days of historical data to predict next day
sequence_length = 60

X_train, y_train = create_sequences(train_scaled, sequence_length)
X_test, y_test = create_sequences(test_scaled, sequence_length)

# Reshape for LSTM input: [samples, time steps, features]
X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")

# 4. BUILD LSTM MODEL
print("\nBuilding LSTM model...")

model = Sequential([
    # First LSTM layer with dropout regularization
    LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)),
    Dropout(0.2),

    # Second LSTM layer
    LSTM(units=50, return_sequences=True),
    Dropout(0.2),

    # Third LSTM layer
    LSTM(units=50, return_sequences=False),
    Dropout(0.2),

    # Output layer
    Dense(units=1)
])

# Compile the model
model.compile(optimizer='adam', loss='mean_squared_error')

print(model.summary())

# 5. TRAIN THE MODEL
print("\nTraining the model...")

# Early stopping to prevent overfitting
early_stop = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    verbose=1,
    callbacks=[early_stop]
)

# 6. MAKE PREDICTIONS
print("\nMaking predictions...")

# Predictions on training data
train_predictions = model.predict(X_train)
train_predictions = scaler.inverse_transform(train_predictions)
y_train_actual = scaler.inverse_transform(y_train.reshape(-1, 1))

# Predictions on test data
test_predictions = model.predict(X_test)
test_predictions = scaler.inverse_transform(test_predictions)
y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

# 7. EVALUATE MODEL PERFORMANCE
print("\n" + "=" * 50)
print("MODEL EVALUATION METRICS")
print("=" * 50)

# Calculate metrics for training data
train_rmse = np.sqrt(mean_squared_error(y_train_actual, train_predictions))
train_mae = mean_absolute_error(y_train_actual, train_predictions)
train_mape = np.mean(np.abs((y_train_actual - train_predictions) / y_train_actual)) * 100

print(f"\nTraining Set Performance:")
print(f"RMSE: ${train_rmse:.2f}")
print(f"MAE: ${train_mae:.2f}")
print(f"MAPE: {train_mape:.2f}%")

# Calculate metrics for test data
test_rmse = np.sqrt(mean_squared_error(y_test_actual, test_predictions))
test_mae = mean_absolute_error(y_test_actual, test_predictions)
test_mape = np.mean(np.abs((y_test_actual - test_predictions) / y_test_actual)) * 100

print(f"\nTest Set Performance:")
print(f"RMSE: ${test_rmse:.2f}")
print(f"MAE: ${test_mae:.2f}")
print(f"MAPE: {test_mape:.2f}%")

# 8. VISUALIZATION
print("\nGenerating visualizations...")

# Plot 1: Training Loss
plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
plt.plot(history.history['loss'])
plt.title('Model Training Loss', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True, alpha=0.3)

# Plot 2: Training Data Predictions
plt.subplot(2, 2, 2)
train_dates = train_data.index[sequence_length:]
plt.plot(train_dates, y_train_actual, label='Actual Price', color='blue', alpha=0.7)
plt.plot(train_dates, train_predictions, label='LSTM Predictions', color='red', alpha=0.7)
plt.title('Training Data: Actual vs Predicted', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Stock Price ($)')
plt.legend()
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# Plot 3: Test Data Predictions
plt.subplot(2, 2, 3)
test_dates = test_data.index[sequence_length:]
plt.plot(test_dates, y_test_actual, label='Actual Price', color='blue', alpha=0.7)
plt.plot(test_dates, test_predictions, label='LSTM Predictions', color='red', alpha=0.7)
plt.title('Test Data: Actual vs Predicted', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Stock Price ($)')
plt.legend()
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# Plot 4: Full Timeline
plt.subplot(2, 2, 4)
# Combine train and test dates
train_dates_full = train_data.index[sequence_length:]
test_dates_full = test_data.index[sequence_length:]
full_dates = pd.concat([pd.Series(train_dates_full), pd.Series(test_dates_full)])

# Combine predictions and flatten
full_predictions = np.concatenate([train_predictions.flatten(), test_predictions.flatten()])
full_actual = np.concatenate([y_train_actual.flatten(), y_test_actual.flatten()])

plt.plot(full_dates, full_actual, label='Actual Price', color='blue', alpha=0.7)
plt.plot(full_dates, full_predictions, label='LSTM Predictions', color='red', alpha=0.7)
plt.axvline(x=test_data.index[0], color='green', linestyle='--',
            label='Train/Test Split', linewidth=2)
plt.title('Full Timeline: Actual vs Predicted', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Stock Price ($)')
plt.legend()
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lstm_stock_prediction_results.png', dpi=300, bbox_inches='tight')
plt.show()

# 9. PREDICTION ERROR ANALYSIS
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
errors = y_test_actual - test_predictions
plt.hist(errors, bins=50, edgecolor='black', alpha=0.7)
plt.title('Prediction Error Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Prediction Error ($)')
plt.ylabel('Frequency')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.scatter(y_test_actual, test_predictions, alpha=0.5)
plt.plot([y_test_actual.min(), y_test_actual.max()],
         [y_test_actual.min(), y_test_actual.max()],
         'r--', linewidth=2)
plt.title('Actual vs Predicted Prices', fontsize=14, fontweight='bold')
plt.xlabel('Actual Price ($)')
plt.ylabel('Predicted Price ($)')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lstm_error_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "=" * 50)
print("Analysis complete! Visualizations saved.")
print("=" * 50)

# 10. SUMMARY COMPARISON TABLE
print("\n" + "=" * 50)
print("SUMMARY OF RESULTS")
print("=" * 50)
print("\nLSTM Model Performance:")
print(f"{'Metric':<20} {'Training':<15} {'Testing':<15}")
print("-" * 50)
print(f"{'RMSE':<20} ${train_rmse:<14.2f} ${test_rmse:<14.2f}")
print(f"{'MAE':<20} ${train_mae:<14.2f} ${test_mae:<14.2f}")
print(f"{'MAPE':<20} {train_mape:<14.2f}% {test_mape:<14.2f}%")
print("=" * 50)

# 11. SAVE THE MODEL (optional)
model.save('lstm_google_stock_model.h5')
print("\nModel saved as 'lstm_google_stock_model.h5'")