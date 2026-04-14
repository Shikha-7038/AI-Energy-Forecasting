"""
Prediction Module - Load trained model and make predictions
"""
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta

class EnergyPredictor:
    def __init__(self, model_path='models/energy_forecast_model.joblib',
                 scaler_path='models/scaler.joblib',
                 feature_cols_path='models/feature_columns.joblib'):
        """
        Load the trained model and preprocessing objects
        """
        print("Loading trained model...")
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.feature_columns = joblib.load(feature_cols_path)
        print("✓ Model loaded successfully!")
    
    def create_features_for_prediction(self, datetime_obj):
        """
        Create the same features used during training for a given datetime
        """
        features = {}
        
        # Basic time features
        features['hour'] = datetime_obj.hour
        features['minute'] = datetime_obj.minute
        features['day_of_week'] = datetime_obj.weekday()
        features['day_of_month'] = datetime_obj.day
        features['month'] = datetime_obj.month
        features['year'] = datetime_obj.year
        features['week_of_year'] = datetime_obj.isocalendar()[1]
        
        # Cyclical encoding
        features['hour_sin'] = np.sin(2 * np.pi * features['hour'] / 24)
        features['hour_cos'] = np.cos(2 * np.pi * features['hour'] / 24)
        features['day_sin'] = np.sin(2 * np.pi * features['day_of_week'] / 7)
        features['day_cos'] = np.cos(2 * np.pi * features['day_of_week'] / 7)
        features['month_sin'] = np.sin(2 * np.pi * features['month'] / 12)
        features['month_cos'] = np.cos(2 * np.pi * features['month'] / 12)
        
        # Categorical features
        features['is_weekend'] = 1 if features['day_of_week'] >= 5 else 0
        
        # Part of day
        if 5 <= features['hour'] < 12:
            features['part_of_day'] = 0
        elif 12 <= features['hour'] < 17:
            features['part_of_day'] = 1
        elif 17 <= features['hour'] < 21:
            features['part_of_day'] = 2
        else:
            features['part_of_day'] = 3
        
        # Season
        if features['month'] in [12, 1, 2]:
            features['season'] = 0
        elif features['month'] in [3, 4, 5]:
            features['season'] = 1
        elif features['month'] in [6, 7, 8]:
            features['season'] = 2
        else:
            features['season'] = 3
        
        # Peak hour
        features['is_peak_hour'] = 1 if features['hour'] in [9, 18] else 0
        
        # Note: Lag and rolling features require historical data
        # For simplicity, we'll use default values (can be enhanced)
        for col in self.feature_columns:
            if col.startswith('lag_') and col not in features:
                features[col] = 85000  # Use average load as placeholder
            if col.startswith('rolling_') and col not in features:
                features[col] = 85000
            if col.startswith('diff_') and col not in features:
                features[col] = 0
        
        # Create DataFrame with correct column order
        features_df = pd.DataFrame([features])
        features_df = features_df.reindex(columns=self.feature_columns, fill_value=0)
        
        return features_df
    
    def predict_single(self, datetime_obj):
        """
        Predict energy consumption for a single datetime
        """
        features = self.create_features_for_prediction(datetime_obj)
        features_scaled = self.scaler.transform(features)
        prediction = self.model.predict(features_scaled)[0]
        
        return prediction
    
    def predict_range(self, start_datetime, hours=24):
        """
        Predict energy consumption for a range of hours
        """
        predictions = []
        dates = []
        
        for i in range(hours):
            current_time = start_datetime + timedelta(hours=i)
            pred = self.predict_single(current_time)
            predictions.append(pred)
            dates.append(current_time)
        
        results = pd.DataFrame({
            'datetime': dates,
            'predicted_energy_mw': predictions
        })
        
        return results

if __name__ == "__main__":
    # Test the predictor
    predictor = EnergyPredictor()
    
    # Test single prediction
    test_time = datetime.now().replace(minute=0, second=0, microsecond=0)
    prediction = predictor.predict_single(test_time)
    
    print(f"\n🔮 Prediction Test:")
    print(f"   Time: {test_time}")
    print(f"   Predicted Energy: {prediction:.2f} MW")
    
    # Test range prediction (next 24 hours)
    predictions_24h = predictor.predict_range(test_time, hours=24)
    
    print(f"\n📊 24-Hour Forecast:")
    print(predictions_24h.to_string(index=False))
    
    # Save forecast
    predictions_24h.to_csv('outputs/24h_forecast.csv', index=False)
    print(f"\n✓ Forecast saved to outputs/24h_forecast.csv")