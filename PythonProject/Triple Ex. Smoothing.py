import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error, mean_absolute_error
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
df.columns = ['Close']
print(f"Total data points: {len(df)}")

# Split data: 80% training, 20% testing
train_size = int(len(df) * 0.8)
train_data = df.iloc[:train_size]['Close']
test_data = df.iloc[train_size:]['Close']

print(f"Training data: {len(train_data)} days (from {train_data.index[0].date()} to {train_data.index[-1].date()})")
print(f"Testing data: {len(test_data)} days (from {test_data.index[0].date()} to {test_data.index[-1].date()})")

# 3. BUILD TRIPLE EXPONENTIAL SMOOTHING MODEL (HOLT-WINTERS)
print("\nBuilding Triple Exponential Smoothing (Holt-Winters) model...")
print("Model captures: Level, Trend, and Seasonality")

# Configure model with 5-day seasonal period (weekly pattern)
seasonal_period = 5  # 5 trading days per week

try:
    # Fit the model on training data
    # trend='add': additive trend component
    # seasonal='add': additive seasonal component
    # seasonal_periods=5: weekly seasonality pattern
    model = ExponentialSmoothing(
        train_data,
        trend='add',
        seasonal='add',
        seasonal_periods=seasonal_period,
        initialization_method='estimated'
    )

    print("\nTraining the model...")
    fitted_model = model.fit(optimized=True)

    print("\nModel Parameters:")
    print(f"Alpha (Level smoothing): {fitted_model.params['smoothing_level']:.4f}")
    print(f"Beta (Trend smoothing): {fitted_model.params['smoothing_trend']:.4f}")
    print(f"Gamma (Seasonal smoothing): {fitted_model.params['smoothing_seasonal']:.4f}")

except Exception as e:
    print(f"\nError with additive model: {e}")
    print("Trying multiplicative seasonal component...")

    model = ExponentialSmoothing(
        train_data,
        trend='add',
        seasonal='mul',
        seasonal_periods=seasonal_period,
        initialization_method='estimated'
    )
    fitted_model = model.fit(optimized=True)

# 4. MAKE PREDICTIONS
print("\nMaking predictions...")

# In-sample predictions (on training data)
train_predictions = fitted_model.fittedvalues

# Out-of-sample predictions (on test data)
test_predictions = fitted_model.forecast(steps=len(test_data))

# 5. EVALUATE MODEL PERFORMANCE
print("\n" + "=" * 50)
print("MODEL EVALUATION METRICS")
print("=" * 50)

# Training set performance
train_rmse = np.sqrt(mean_squared_error(train_data, train_predictions))
train_mae = mean_absolute_error(train_data, train_predictions)
train_mape = np.mean(np.abs((train_data - train_predictions) / train_data)) * 100

print(f"\nTraining Set Performance:")
print(f"RMSE: ${train_rmse:.2f}")
print(f"MAE: ${train_mae:.2f}")
print(f"MAPE: {train_mape:.2f}%")

# Test set performance
test_rmse = np.sqrt(mean_squared_error(test_data, test_predictions))
test_mae = mean_absolute_error(test_data, test_predictions)
test_mape = np.mean(np.abs((test_data - test_predictions) / test_data)) * 100

print(f"\nTest Set Performance:")
print(f"RMSE: ${test_rmse:.2f}")
print(f"MAE: ${test_mae:.2f}")
print(f"MAPE: {test_mape:.2f}%")

# 6. VISUALIZATION
print("\nGenerating visualizations...")

plt.figure(figsize=(15, 10))

# Plot 1: Training Data Predictions
plt.subplot(2, 2, 1)
plt.plot(train_data.index, train_data, label='Actual Price', color='blue', alpha=0.7)
plt.plot(train_data.index, train_predictions, label='TES Predictions', color='red', alpha=0.7)
plt.title('Training Data: Actual vs Predicted', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Stock Price ($)')
plt.legend()
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# Plot 2: Test Data Predictions
plt.subplot(2, 2, 2)
plt.plot(test_data.index, test_data, label='Actual Price', color='blue', alpha=0.7)
plt.plot(test_data.index, test_predictions, label='TES Predictions', color='red', alpha=0.7)
plt.title('Test Data: Actual vs Predicted', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Stock Price ($)')
plt.legend()
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# Plot 3: Full Timeline
plt.subplot(2, 2, 3)
plt.plot(train_data.index, train_data, label='Training Actual', color='blue', alpha=0.5)
plt.plot(train_data.index, train_predictions, label='Training Predictions', color='red', alpha=0.5)
plt.plot(test_data.index, test_data, label='Test Actual', color='blue', linewidth=2)
plt.plot(test_data.index, test_predictions, label='Test Predictions', color='red', linewidth=2)
plt.axvline(x=test_data.index[0], color='green', linestyle='--',
            label='Train/Test Split', linewidth=2)
plt.title('Full Timeline: Actual vs Predicted', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Stock Price ($)')
plt.legend()
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# Plot 4: Decomposition Components
plt.subplot(2, 2, 4)
# Plot trend and seasonal components
if hasattr(fitted_model, 'level'):
    plt.plot(fitted_model.level.index, fitted_model.level, label='Level', alpha=0.7)
if hasattr(fitted_model, 'trend'):
    plt.plot(fitted_model.trend.index, fitted_model.trend, label='Trend', alpha=0.7)
plt.title('Model Components (Level & Trend)', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Component Value')
plt.legend()
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('tes_stock_prediction_results.png', dpi=300, bbox_inches='tight')
plt.show()

# 7. PREDICTION ERROR ANALYSIS
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
errors = test_data.values - test_predictions.values
plt.hist(errors, bins=50, edgecolor='black', alpha=0.7)
plt.title('Prediction Error Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Prediction Error ($)')
plt.ylabel('Frequency')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.scatter(test_data, test_predictions, alpha=0.5)
plt.plot([test_data.min(), test_data.max()],
         [test_data.min(), test_data.max()],
         'r--', linewidth=2)
plt.title('Actual vs Predicted Prices', fontsize=14, fontweight='bold')
plt.xlabel('Actual Price ($)')
plt.ylabel('Predicted Price ($)')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('tes_error_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 8. RESIDUAL ANALYSIS
plt.figure(figsize=(15, 5))

# Residuals over time
plt.subplot(1, 3, 1)
residuals = test_data.values - test_predictions.values
plt.plot(test_data.index, residuals)
plt.axhline(y=0, color='r', linestyle='--')
plt.title('Residuals Over Time', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Residual ($)')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# Residual histogram
plt.subplot(1, 3, 2)
plt.hist(residuals, bins=30, edgecolor='black', alpha=0.7)
plt.title('Residual Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Residual ($)')
plt.ylabel('Frequency')
plt.grid(True, alpha=0.3)

# Q-Q plot (manually created)
plt.subplot(1, 3, 3)
from scipy import stats

stats.probplot(residuals, dist="norm", plot=plt)
plt.title('Q-Q Plot', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('tes_residual_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "=" * 50)
print("Analysis complete! Visualizations saved.")
print("=" * 50)

# 9. SUMMARY COMPARISON TABLE
print("\n" + "=" * 50)
print("SUMMARY OF RESULTS")
print("=" * 50)
print("\nTriple Exponential Smoothing Model Performance:")
print(f"{'Metric':<20} {'Training':<15} {'Testing':<15}")
print("-" * 50)
print(f"{'RMSE':<20} ${train_rmse:<14.2f} ${test_rmse:<14.2f}")
print(f"{'MAE':<20} ${train_mae:<14.2f} ${test_mae:<14.2f}")
print(f"{'MAPE':<20} {train_mape:<14.2f}% {test_mape:<14.2f}%")
print("=" * 50)

# 10. SAVE RESULTS TO CSV
results_df = pd.DataFrame({
    'Date': test_data.index,
    'Actual_Price': test_data.values,
    'Predicted_Price': test_predictions.values,
    'Error': test_data.values - test_predictions.values,
    'Absolute_Error': np.abs(test_data.values - test_predictions.values),
    'Percentage_Error': np.abs((test_data.values - test_predictions.values) / test_data.values) * 100
})

results_df.to_csv('tes_predictions.csv', index=False)
print("\nPrediction results saved to 'tes_predictions.csv'")