"""
Feature Engineering Module for Energy Forecasting
Creates time-based features that help the model learn patterns
"""
import pandas as pd
import numpy as np
from datetime import datetime

class FeatureEngineer:
    def __init__(self, df):
        self.df = df.copy()
        
    def create_temporal_features(self):
        """Create time-based features from datetime"""
        print("\n" + "="*60)
        print("STEP 1: Creating Temporal Features")
        print("="*60)
        
        # Ensure datetime is index
        if 'datetime' in self.df.columns:
            self.df['datetime'] = pd.to_datetime(self.df['datetime'])
            self.df.set_index('datetime', inplace=True)
        
        # Basic time features
        self.df['hour'] = self.df.index.hour
        self.df['minute'] = self.df.index.minute
        self.df['day_of_week'] = self.df.index.dayofweek
        self.df['day_of_month'] = self.df.index.day
        self.df['month'] = self.df.index.month
        self.df['year'] = self.df.index.year
        self.df['week_of_year'] = self.df.index.isocalendar().week
        
        # Cyclical encoding for hour
        self.df['hour_sin'] = np.sin(2 * np.pi * self.df['hour'] / 24)
        self.df['hour_cos'] = np.cos(2 * np.pi * self.df['hour'] / 24)
        
        # Cyclical encoding for day of week
        self.df['day_sin'] = np.sin(2 * np.pi * self.df['day_of_week'] / 7)
        self.df['day_cos'] = np.cos(2 * np.pi * self.df['day_of_week'] / 7)
        
        # Cyclical encoding for month
        self.df['month_sin'] = np.sin(2 * np.pi * self.df['month'] / 12)
        self.df['month_cos'] = np.cos(2 * np.pi * self.df['month'] / 12)
        
        print(f"✓ Created temporal features")
        print(f"  Current columns: {list(self.df.columns)[:5]}...")
        
        return self  # Return self for method chaining
    
    def create_categorical_features(self):
        """Create categorical features from temporal data"""
        print("\n" + "="*60)
        print("STEP 2: Creating Categorical Features")
        print("="*60)
        
        # Weekend flag
        self.df['is_weekend'] = (self.df['day_of_week'] >= 5).astype(int)
        
        # Part of day
        def get_part_of_day(hour):
            if 5 <= hour < 12:
                return 0  # Morning
            elif 12 <= hour < 17:
                return 1  # Afternoon
            elif 17 <= hour < 21:
                return 2  # Evening
            else:
                return 3  # Night
        
        self.df['part_of_day'] = self.df['hour'].apply(get_part_of_day)
        
        # Season
        def get_season(month):
            if month in [12, 1, 2]:
                return 0  # Winter
            elif month in [3, 4, 5]:
                return 1  # Spring
            elif month in [6, 7, 8]:
                return 2  # Summer
            else:
                return 3  # Fall
        
        self.df['season'] = self.df['month'].apply(get_season)
        
        # Peak hour flag
        self.df['is_peak_hour'] = ((self.df['hour'] == 9) | (self.df['hour'] == 18)).astype(int)
        
        print(f"✓ Created categorical features")
        
        return self  # Return self for method chaining
    
    def create_lag_features(self, lags=[1, 2, 3, 6, 12, 24]):
        """Create lag features (previous values) for time series prediction"""
        print("\n" + "="*60)
        print("STEP 3: Creating Lag Features")
        print("="*60)
        
        for lag in lags:
            self.df[f'lag_{lag}h'] = self.df['energy_mw'].shift(lag)
        
        print(f"✓ Created {len(lags)} lag features")
        
        return self  # Return self for method chaining
    
    def create_rolling_features(self, windows=[6, 12, 24]):
        """Create rolling window statistics"""
        print("\n" + "="*60)
        print("STEP 4: Creating Rolling Window Features")
        print("="*60)
        
        for window in windows:
            # Rolling mean
            self.df[f'rolling_mean_{window}h'] = self.df['energy_mw'].rolling(window=window).mean()
            
            # Rolling std (volatility)
            self.df[f'rolling_std_{window}h'] = self.df['energy_mw'].rolling(window=window).std()
        
        print(f"✓ Created rolling features")
        
        return self  # Return self for method chaining
    
    def create_diff_features(self):
        """Create difference features (rate of change)"""
        print("\n" + "="*60)
        print("STEP 5: Creating Difference Features")
        print("="*60)
        
        # Hourly change
        self.df['diff_1h'] = self.df['energy_mw'].diff(1)
        
        # Daily change
        self.df['diff_24h'] = self.df['energy_mw'].diff(24)
        
        # Rate of change (percentage)
        self.df['pct_change_1h'] = self.df['energy_mw'].pct_change(1) * 100
        
        print("✓ Created difference features")
        
        return self  # Return self for method chaining
    
    def clean_features(self):
        """Remove rows with NaN values from feature creation"""
        print("\n" + "="*60)
        print("STEP 6: Cleaning Features")
        print("="*60)
        
        before = len(self.df)
        self.df = self.df.dropna()
        after = len(self.df)
        
        print(f"✓ Removed {before - after} rows with NaN values")
        print(f"✓ Final dataset shape: {self.df.shape}")
        
        return self  # Return self for method chaining
    
    def get_feature_columns(self):
        """Return list of feature columns (exclude target)"""
        exclude_cols = ['energy_mw']
        feature_cols = [col for col in self.df.columns if col not in exclude_cols]
        
        print(f"\n✓ Total features created: {len(feature_cols)}")
        
        return feature_cols
    
    def save_features(self, output_path='data/processed/energy_features.csv'):
        """Save feature-engineered dataset"""
        import os
        os.makedirs('data/processed', exist_ok=True)
        
        # Reset index to save datetime as column
        df_to_save = self.df.reset_index()
        df_to_save.to_csv(output_path, index=False)
        
        print(f"\n✓ Feature-engineered data saved to {output_path}")
        
        return output_path

if __name__ == "__main__":
    # Load processed data
    processed_data = pd.read_csv('data/processed/energy_clean.csv', parse_dates=['datetime'])
    
    # Create features
    engineer = FeatureEngineer(processed_data)
    
    # Apply all feature engineering steps
    engineer.create_temporal_features()
    engineer.create_categorical_features()
    engineer.create_lag_features()
    engineer.create_rolling_features()
    engineer.create_diff_features()
    engineer.clean_features()
    
    # Save feature-engineered data
    engineer.save_features()
    
    # Display feature information
    feature_cols = engineer.get_feature_columns()
    
    print("\n" + "="*60)
    print("FEATURE ENGINEERING COMPLETE!")
    print("="*60)
    print(f"\nFinal dataset shape: {engineer.df.shape}")
    print(f"Features: {len(feature_cols)}")