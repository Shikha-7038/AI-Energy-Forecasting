def train_model(df):
    """Train the forecasting model"""
    print("\n🤖 Training model...")
    
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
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
    
    return model, y_test, y_pred, metrics