"""
Data Preprocessing Module for Energy Consumption Data
"""
import pandas as pd
import numpy as np
from datetime import datetime

class EnergyDataPreprocessor:
    def __init__(self, filepath='data/raw/pjm_hourly_energy.csv'):
        self.filepath = filepath
        self.df = None
        self.original_shape = None
        
    def load_data(self):
        """Load the PJM energy consumption dataset"""
        print("="*60)
        print("STEP 1: Loading Dataset")
        print("="*60)
        
        self.df = pd.read_csv(self.filepath, parse_dates=['datetime'])
        self.original_shape = self.df.shape
        
        print(f"✓ Loaded {self.df.shape[0]} records")
        print(f"✓ Columns: {list(self.df.columns)}")
        print(f"✓ Date range: {self.df['datetime'].min()} to {self.df['datetime'].max()}")
        
        return self.df
    
    def check_data_quality(self):
        """Check for missing values, duplicates, and data quality issues"""
        print("\n" + "="*60)
        print("STEP 2: Data Quality Check")
        print("="*60)
        
        # Check missing values
        missing = self.df.isnull().sum()
        if missing.sum() > 0:
            print(f"⚠ Missing values found:\n{missing[missing > 0]}")
        else:
            print("✓ No missing values found")
        
        # Check duplicates
        duplicates = self.df.duplicated(subset=['datetime']).sum()
        if duplicates > 0:
            print(f"⚠ Found {duplicates} duplicate timestamps")
        else:
            print("✓ No duplicate timestamps found")
        
        # Check data types
        print(f"\n✓ Data types:\n{self.df.dtypes}")
        
        # Basic statistics
        print(f"\n✓ Energy statistics (MW):")
        print(f"   Min: {self.df['energy_mw'].min():.0f}")
        print(f"   Max: {self.df['energy_mw'].max():.0f}")
        print(f"   Mean: {self.df['energy_mw'].mean():.0f}")
        print(f"   Std: {self.df['energy_mw'].std():.0f}")
        
        return missing.sum(), duplicates
    
    def handle_missing_values(self, method='ffill'):
        """Handle missing values in the dataset"""
        print("\n" + "="*60)
        print("STEP 3: Handling Missing Values")
        print("="*60)
        
        missing_before = self.df.isnull().sum().sum()
        
        if missing_before > 0:
            if method == 'ffill':
                self.df = self.df.fillna(method='ffill')
            elif method == 'interpolate':
                self.df['energy_mw'] = self.df['energy_mw'].interpolate(method='linear')
            elif method == 'drop':
                self.df = self.df.dropna()
            
            missing_after = self.df.isnull().sum().sum()
            print(f"✓ Missing values: {missing_before} → {missing_after}")
        else:
            print("✓ No missing values to handle")
        
        return self.df
    
    def remove_outliers(self, method='iqr'):
        """Remove outliers from energy consumption data"""
        print("\n" + "="*60)
        print("STEP 4: Removing Outliers")
        print("="*60)
        
        before_count = len(self.df)
        
        if method == 'iqr':
            # IQR method
            Q1 = self.df['energy_mw'].quantile(0.25)
            Q3 = self.df['energy_mw'].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR
            
            outliers = self.df[(self.df['energy_mw'] < lower_bound) | 
                               (self.df['energy_mw'] > upper_bound)]
            self.df = self.df[(self.df['energy_mw'] >= lower_bound) & 
                              (self.df['energy_mw'] <= upper_bound)]
            
        elif method == 'zscore':
            # Z-score method
            from scipy import stats
            z_scores = np.abs(stats.zscore(self.df['energy_mw']))
            outliers = self.df[z_scores > 3]
            self.df = self.df[z_scores <= 3]
        
        after_count = len(self.df)
        removed = before_count - after_count
        
        if removed > 0:
            print(f"✓ Removed {removed} outliers ({removed/before_count*100:.2f}%)")
        else:
            print("✓ No outliers detected")
        
        return self.df
    
    def resample_data(self, frequency='H'):
        """Resample data to consistent hourly frequency"""
        print("\n" + "="*60)
        print("STEP 5: Resampling to Consistent Frequency")
        print("="*60)
        
        # Set datetime as index
        self.df = self.df.set_index('datetime')
        
        # Resample to ensure hourly data
        self.df = self.df.resample(frequency).mean()
        
        # Forward fill any missing hours
        self.df = self.df.fillna(method='ffill')
        
        print(f"✓ Resampled to {frequency} frequency")
        print(f"✓ Final shape: {self.df.shape}")
        
        return self.df
    
    def save_processed_data(self, output_path='data/processed/energy_clean.csv'):
        """Save the cleaned dataset"""
        import os
        os.makedirs('data/processed', exist_ok=True)
        
        # Reset index to have datetime as column
        df_to_save = self.df.reset_index()
        df_to_save.to_csv(output_path, index=False)
        
        print(f"\n✓ Cleaned data saved to {output_path}")
        
        return output_path

if __name__ == "__main__":
    # Test the preprocessing pipeline
    preprocessor = EnergyDataPreprocessor()
    
    # Run preprocessing steps
    df = preprocessor.load_data()
    preprocessor.check_data_quality()
    preprocessor.handle_missing_values()
    preprocessor.remove_outliers()
    preprocessor.resample_data()
    preprocessor.save_processed_data()
    
    print("\n" + "="*60)
    print("PREPROCESSING COMPLETE!")
    print("="*60)