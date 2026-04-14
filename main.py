"""
Main Execution Script for AI-Powered Energy Consumption Forecasting System
Complete working version
"""
import pandas as pd
import numpy as np
import warnings
import os
warnings.filterwarnings('ignore')

print("""
╔═══════════════════════════════════════════════════════════════╗
║                                                               ║
║   AI-POWERED ENERGY CONSUMPTION FORECASTING SYSTEM            ║
║                                                               ║
║   A complete machine learning pipeline for energy prediction ║
║                                                               ║
╚═══════════════════════════════════════════════════════════════╝
""")

def generate_data():
    """Generate synthetic energy data"""
    print("\n📊 Generating energy consumption data...")
    
    dates = pd.date_range(start='2020-01-01', end='2023-12-31', freq='H')
    n_hours = len(dates)
    
    # Create realistic patterns
    hour = dates.hour
    day_of_week = dates.dayofweek
    month = dates.month
    
    # Base load (MW)
    energy = 50000 * np.ones(n_hours)
    
    # Daily pattern
    energy += 15000 * np.sin(2 * np.pi * (hour - 9) / 24)
    energy += 10000 * np.sin(2 * np.pi * (hour - 18) / 24)
    
    # Weekend reduction
    weekend_mask = (day_of_week >= 5)
    energy[weekend_mask] *= 0.8
    
    # Seasonal pattern
    seasonal = 5000 * np.sin(2 * np.pi * (month - 1) / 12)
    energy += seasonal
    
    # Add noise
    energy += np.random.normal(0, 2000, n_hours)
    energy = np.clip(energy, 30000, 90000)
    
    df = pd.DataFrame({
        'datetime': dates,
        'energy_mw': np.round(energy, 2)
    })
    
    # Create directories
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    
    df.to_csv('data/raw/pjm_hourly_energy.csv', index=False)
    print(f"✓ Generated {len(df)} records")
    print(f"  Date range: {df['datetime'].min()} to {df['datetime'].max()}")
    print(f"  Energy range: {df['energy_mw'].min():.0f} - {df['energy_mw'].max():.0f} MW")
    
    return df

def preprocess_data(df):
    """Preprocess the data"""
    print("\n🧹 Preprocessing data...")
    
    # Set datetime as index
    df['datetime'] = pd.to_datetime(df['datetime'])
    df.set_index('datetime', inplace=True)
    
    # Check for missing values
    if df.isnull().sum().sum() > 0:
        df = df.fillna(method='ffill')
        print("✓ Filled missing values")
    
    # Remove outliers using IQR
    Q1 = df['energy_mw'].quantile(0.25)
    Q3 = df['energy_mw'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 3 * IQR
    upper_bound = Q3 + 3 * IQR
    
    before = len(df)
    df = df[(df['energy_mw'] >= lower_bound) & (df['energy_mw'] <= upper_bound)]
    after = len(df)
    
    if before - after > 0:
        print(f"✓ Removed {before - after} outliers")
    
    # Save cleaned data
    df.reset_index().to_csv('data/processed/energy_clean.csv', index=False)
    print(f"✓ Saved cleaned data to data/processed/energy_clean.csv")
    
    return df

def create_features(df):
    """Create features for modeling"""
    print("\n⚙️ Creating features...")
    
    # Make a copy
    df = df.copy()
    
    # Reset index to access datetime
    if df.index.name == 'datetime':
        df = df.reset_index()
    
    df['datetime'] = pd.to_datetime(df['datetime'])
    
    # Time features
    df['hour'] = df['datetime'].dt.hour
    df['day_of_week'] = df['datetime'].dt.dayofweek
    df['month'] = df['datetime'].dt.month
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # Cyclical features
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    # Lag features (need to sort by datetime first)
    df = df.sort_values('datetime')
    df['lag_1h'] = df['energy_mw'].shift(1)
    df['lag_24h'] = df['energy_mw'].shift(24)
    df['lag_168h'] = df['energy_mw'].shift(168)  # One week
    
    # Rolling features
    df['rolling_mean_24h'] = df['energy_mw'].rolling(window=24).mean()
    df['rolling_std_24h'] = df['energy_mw'].rolling(window=24).std()
    
    # Difference features
    df['diff_1h'] = df['energy_mw'].diff(1)
    df['diff_24h'] = df['energy_mw'].diff(24)
    
    # Drop NaN values
    before = len(df)
    df = df.dropna()
    after = len(df)
    
    print(f"✓ Created {len(df.columns)} total columns")
    print(f"✓ Removed {before - after} rows with NaN values")
    print(f"✓ Final shape: {df.shape}")
    
    # Save features
    df.to_csv('data/processed/energy_features.csv', index=False)
    print(f"✓ Saved features to data/processed/energy_features.csv")
    
    return df

def train_model(df):
    """Train the forecasting model"""
    print("\n🤖 Training model...")
    
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    # Define features and target
    exclude_cols = ['datetime', 'energy_mw']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    X = df[feature_cols]
    y = df['energy_mw']
    
    print(f"Features: {len(feature_cols)}")
    print(f"Samples: {len(X)}")
    
    # Split data (time series split)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"Training set: {len(X_train)} samples")
    print(f"Testing set: {len(X_test)} samples")
    
    # Train model
    print("\nTraining Random Forest...")
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    
    model.fit(X_train, y_train)
    print("✓ Model training complete!")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    
    # Create metrics dictionary
    metrics = {
        'MAE': mae,
        'RMSE': rmse,
        'R2': r2,
        'MAPE': mape
    }
    
    print("\n" + "="*60)
    print("📊 MODEL PERFORMANCE")
    print("="*60)
    print(f"Mean Absolute Error (MAE):  {mae:.2f} MW")
    print(f"Root Mean Square Error:     {rmse:.2f} MW")
    print(f"R² Score:                   {r2:.4f}")
    print(f"MAPE:                       {mape:.2f}%")
    
    # Interpretation
    avg_load = y_test.mean()
    error_percentage = (mae / avg_load) * 100
    print(f"\n💡 Interpretation:")
    print(f"   Average load: {avg_load:.0f} MW")
    print(f"   Prediction error: {error_percentage:.1f}% of average load")
    
    if r2 > 0.9:
        print(f"   ✅ Excellent model! Explains >90% of variance")
    elif r2 > 0.7:
        print(f"   👍 Good model! Explains >70% of variance")
    else:
        print(f"   ⚠ Model could be improved")
    
    # Feature importance
    importance_df = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n⭐ Top 10 Most Important Features:")
    for i, row in importance_df.head(10).iterrows():
        print(f"  {row['feature']:20s}: {row['importance']:.4f}")
    
    # Save model
    import joblib
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/energy_forecast_model.joblib')
    joblib.dump(feature_cols, 'models/feature_columns.joblib')
    print("\n✓ Model saved to models/energy_forecast_model.joblib")
    print("✓ Feature columns saved to models/feature_columns.joblib")
    
    return model, y_test, y_pred, metrics

def create_visualizations(df, y_test, y_pred):
    """Create visualizations"""
    print("\n📈 Creating visualizations...")
    
    import matplotlib.pyplot as plt
    
    os.makedirs('images', exist_ok=True)
    
    # Get test dates
    df_test = df.tail(len(y_test)).copy()
    test_dates = pd.to_datetime(df_test['datetime'])
    
    # Plot 1: Actual vs Predicted
    fig, ax = plt.subplots(figsize=(15, 6))
    
    # Plot first 500 points for clarity
    n_points = min(500, len(y_test))
    ax.plot(test_dates[:n_points], y_test[:n_points], label='Actual', alpha=0.7, linewidth=1, color='blue')
    ax.plot(test_dates[:n_points], y_pred[:n_points], label='Predicted', alpha=0.7, linewidth=1, linestyle='--', color='red')
    
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Energy Consumption (MW)', fontsize=12)
    ax.set_title('Actual vs Predicted Energy Consumption', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('images/time_series_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✓ Saved: images/time_series_comparison.png")
    
    # Plot 2: Scatter plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    ax.scatter(y_test, y_pred, alpha=0.3, s=10, color='green')
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2, label='Perfect Prediction')
    
    ax.set_xlabel('Actual Energy (MW)', fontsize=12)
    ax.set_ylabel('Predicted Energy (MW)', fontsize=12)
    ax.set_title('Actual vs Predicted Scatter Plot', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('images/scatter_plot.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✓ Saved: images/scatter_plot.png")
    
    # Plot 3: Hourly pattern
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Add hour column if not present
    if 'hour' not in df.columns:
        df['hour'] = pd.to_datetime(df['datetime']).dt.hour
    
    hourly_avg = df.groupby('hour')['energy_mw'].mean()
    
    ax.plot(hourly_avg.index, hourly_avg.values, 'b-o', linewidth=2, markersize=6)
    ax.set_xlabel('Hour of Day', fontsize=12)
    ax.set_ylabel('Average Energy (MW)', fontsize=12)
    ax.set_title('Average Daily Energy Consumption Pattern', fontsize=14, fontweight='bold')
    ax.set_xticks(range(0, 24, 2))
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('images/hourly_pattern.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✓ Saved: images/hourly_pattern.png")
    
    # Plot 4: Residuals
    fig, ax = plt.subplots(figsize=(10, 6))
    
    residuals = y_test - y_pred
    ax.hist(residuals, bins=50, edgecolor='black', alpha=0.7, color='purple')
    ax.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    ax.set_xlabel('Prediction Error (MW)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Distribution of Prediction Errors', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('images/residuals.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✓ Saved: images/residuals.png")
    
    print("\n✓ All visualizations saved to 'images/' directory!")

def run_complete_pipeline():
    """Run the complete pipeline"""
    
    print("\n" + "🔄" * 30)
    print("STARTING COMPLETE PIPELINE")
    print("🔄" * 30)
    
    # Step 1: Generate data
    df_raw = generate_data()
    
    # Step 2: Preprocess
    df_clean = preprocess_data(df_raw)
    
    # Step 3: Create features
    df_features = create_features(df_clean)
    
    # Step 4: Train model
    model, y_test, y_pred, metrics = train_model(df_features)
    
    # Step 5: Create visualizations
    create_visualizations(df_features, y_test, y_pred)
    
    print("\n" + "="*60)
    print("✅ PROJECT COMPLETED SUCCESSFULLY!")
    print("="*60)
    
    print("\n📁 Output Files Generated:")
    print("   📊 data/raw/pjm_hourly_energy.csv - Raw dataset")
    print("   📊 data/processed/energy_clean.csv - Cleaned data")
    print("   📊 data/processed/energy_features.csv - Feature-engineered data")
    print("   🤖 models/energy_forecast_model.joblib - Trained model")
    print("   🤖 models/feature_columns.joblib - Feature names")
    print("   📈 images/time_series_comparison.png - Actual vs Predicted plot")
    print("   📈 images/scatter_plot.png - Scatter plot")
    print("   📈 images/hourly_pattern.png - Daily pattern")
    print("   📈 images/residuals.png - Error distribution")
    
    print("\n💡 Next Steps:")
    print("   1. Check the generated images in 'images/' folder")
    print("   2. Load the model: joblib.load('models/energy_forecast_model.joblib')")
    print("   3. Make predictions on new data")
    print("   4. Upload to GitHub with the provided README")
    
    return model, metrics, y_pred

if __name__ == "__main__":
    model, metrics, predictions = run_complete_pipeline()