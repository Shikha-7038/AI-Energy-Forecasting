"""
Visualization Module for Energy Forecasting Results
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class EnergyVisualizer:
    def __init__(self, df, y_test, y_pred, metrics):
        """
        Initialize visualizer with test data and predictions
        
        Parameters:
        -----------
        df : DataFrame
            Original dataframe with datetime index
        y_test : array
            Actual values
        y_pred : array
            Predicted values
        metrics : dict
            Model performance metrics
        """
        self.df = df
        self.y_test = y_test
        self.y_pred = y_pred
        self.metrics = metrics
        
        # Create output directory
        os.makedirs('outputs', exist_ok=True)
        os.makedirs('images', exist_ok=True)
        
    def plot_time_series_comparison(self, samples=500):
        """Plot actual vs predicted energy consumption over time"""
        print("\n" + "="*60)
        print("Generating Time Series Comparison Plot")
        print("="*60)
        
        fig, ax = plt.subplots(figsize=(15, 6))
        
        # Get the datetime indices for test set
        test_dates = self.df.iloc[-len(self.y_test):]['datetime']
        
        # Plot only first 'samples' points for clarity
        if samples:
            test_dates = test_dates.iloc[:samples]
            y_test_plot = self.y_test[:samples]
            y_pred_plot = self.y_pred[:samples]
        else:
            y_test_plot = self.y_test
            y_pred_plot = self.y_pred
        
        ax.plot(test_dates, y_test_plot, label='Actual Consumption', 
                color='blue', alpha=0.7, linewidth=1)
        ax.plot(test_dates, y_pred_plot, label='Predicted Consumption', 
                color='red', alpha=0.7, linewidth=1, linestyle='--')
        
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Energy Consumption (MW)', fontsize=12)
        ax.set_title('Actual vs Predicted Energy Consumption', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Add metrics text box
        textstr = f'MAE: {self.metrics["MAE"]:.2f} MW\nRMSE: {self.metrics["RMSE"]:.2f} MW\nR²: {self.metrics["R2"]:.4f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)
        
        plt.tight_layout()
        plt.savefig('images/time_series_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Saved: images/time_series_comparison.png")
        
        return fig
    
    def plot_scatter_actual_vs_predicted(self):
        """Create scatter plot of actual vs predicted values"""
        print("\n" + "="*60)
        print("Generating Actual vs Predicted Scatter Plot")
        print("="*60)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        ax.scatter(self.y_test, self.y_pred, alpha=0.5, s=10)
        
        # Add perfect prediction line
        min_val = min(self.y_test.min(), self.y_pred.min())
        max_val = max(self.y_test.max(), self.y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', 
                label='Perfect Prediction', linewidth=2)
        
        ax.set_xlabel('Actual Energy (MW)', fontsize=12)
        ax.set_ylabel('Predicted Energy (MW)', fontsize=12)
        ax.set_title('Actual vs Predicted Energy Consumption', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Add correlation coefficient
        correlation = np.corrcoef(self.y_test, self.y_pred)[0, 1]
        ax.text(0.05, 0.95, f'Correlation: {correlation:.4f}', 
                transform=ax.transAxes, fontsize=11,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig('images/scatter_plot.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Saved: images/scatter_plot.png")
        
        return fig
    
    def plot_residuals(self):
        """Plot residuals (prediction errors)"""
        print("\n" + "="*60)
        print("Generating Residuals Plot")
        print("="*60)
        
        residuals = self.y_test - self.y_pred
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Residuals over time
        test_dates = self.df.iloc[-len(self.y_test):]['datetime']
        axes[0, 0].plot(test_dates, residuals, alpha=0.5, linewidth=0.5)
        axes[0, 0].axhline(y=0, color='r', linestyle='--', linewidth=1)
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('Residual (MW)')
        axes[0, 0].set_title('Residuals Over Time')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Histogram of residuals
        axes[0, 1].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
        axes[0, 1].axvline(x=0, color='r', linestyle='--', linewidth=1)
        axes[0, 1].set_xlabel('Residual (MW)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Distribution of Residuals')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot (Normality Check)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Residuals vs Predicted
        axes[1, 1].scatter(self.y_pred, residuals, alpha=0.5, s=10)
        axes[1, 1].axhline(y=0, color='r', linestyle='--', linewidth=1)
        axes[1, 1].set_xlabel('Predicted Energy (MW)')
        axes[1, 1].set_ylabel('Residual (MW)')
        axes[1, 1].set_title('Residuals vs Predicted Values')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle('Model Residual Analysis', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('images/residuals_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Saved: images/residuals_analysis.png")
        
        # Print residual statistics
        print(f"\nResidual Statistics:")
        print(f"  Mean: {residuals.mean():.2f} MW")
        print(f"  Std: {residuals.std():.2f} MW")
        print(f"  Min: {residuals.min():.2f} MW")
        print(f"  Max: {residuals.max():.2f} MW")
        
        return fig
    
    def plot_feature_importance(self, feature_importance, top_n=15):
        """Plot feature importance from tree-based models"""
        print("\n" + "="*60)
        print("Generating Feature Importance Plot")
        print("="*60)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        top_features = feature_importance.head(top_n)
        
        bars = ax.barh(range(len(top_features)), top_features['importance'].values)
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features['feature'].values)
        ax.set_xlabel('Feature Importance', fontsize=12)
        ax.set_title(f'Top {top_n} Most Important Features', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        
        # Add value labels
        for i, (idx, row) in enumerate(top_features.iterrows()):
            ax.text(row['importance'] + 0.001, i, f'{row["importance"]:.4f}', 
                   va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig('images/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Saved: images/feature_importance.png")
        
        return fig
    
    def plot_hourly_pattern(self):
        """Plot average energy consumption by hour"""
        print("\n" + "="*60)
        print("Generating Hourly Pattern Plot")
        print("="*60)
        
        # Get the original data with datetime
        df_original = pd.read_csv('data/processed/energy_clean.csv', parse_dates=['datetime'])
        df_original['hour'] = df_original['datetime'].dt.hour
        
        hourly_avg = df_original.groupby('hour')['energy_mw'].agg(['mean', 'std']).reset_index()
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(hourly_avg['hour'], hourly_avg['mean'], 'b-o', linewidth=2, markersize=6)
        ax.fill_between(hourly_avg['hour'], 
                        hourly_avg['mean'] - hourly_avg['std'],
                        hourly_avg['mean'] + hourly_avg['std'],
                        alpha=0.2, color='blue')
        
        ax.set_xlabel('Hour of Day', fontsize=12)
        ax.set_ylabel('Average Energy Consumption (MW)', fontsize=12)
        ax.set_title('Average Daily Energy Consumption Pattern', fontsize=14, fontweight='bold')
        ax.set_xticks(range(0, 24, 2))
        ax.grid(True, alpha=0.3)
        
        # Highlight peak hours
        peak_hours = [9, 18]  # 9 AM and 6 PM
        for hour in peak_hours:
            ax.axvline(x=hour, color='red', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        plt.savefig('images/hourly_pattern.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Saved: images/hourly_pattern.png")
        
        return fig
    
    def plot_weekly_pattern(self):
        """Plot average energy consumption by day of week"""
        print("\n" + "="*60)
        print("Generating Weekly Pattern Plot")
        print("="*60)
        
        df_original = pd.read_csv('data/processed/energy_clean.csv', parse_dates=['datetime'])
        df_original['day_of_week'] = df_original['datetime'].dt.dayofweek
        
        days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        weekly_avg = df_original.groupby('day_of_week')['energy_mw'].mean().reset_index()
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = ['green' if day < 5 else 'orange' for day in range(7)]
        bars = ax.bar(days, weekly_avg['energy_mw'], color=colors, alpha=0.7)
        
        ax.set_xlabel('Day of Week', fontsize=12)
        ax.set_ylabel('Average Energy Consumption (MW)', fontsize=12)
        ax.set_title('Average Weekly Energy Consumption Pattern', fontsize=14, fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars, weekly_avg['energy_mw']):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
                   f'{value:.0f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig('images/weekly_pattern.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Saved: images/weekly_pattern.png")
        
        return fig
    
    def plot_seasonal_pattern(self):
        """Plot average energy consumption by season"""
        print("\n" + "="*60)
        print("Generating Seasonal Pattern Plot")
        print("="*60)
        
        df_original = pd.read_csv('data/processed/energy_clean.csv', parse_dates=['datetime'])
        df_original['month'] = df_original['datetime'].dt.month
        
        # Define seasons
        def get_season(month):
            if month in [12, 1, 2]:
                return 'Winter'
            elif month in [3, 4, 5]:
                return 'Spring'
            elif month in [6, 7, 8]:
                return 'Summer'
            else:
                return 'Fall'
        
        df_original['season'] = df_original['month'].apply(get_season)
        seasonal_avg = df_original.groupby('season')['energy_mw'].mean().reindex(['Winter', 'Spring', 'Summer', 'Fall'])
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = ['lightblue', 'lightgreen', 'salmon', 'gold']
        bars = ax.bar(seasonal_avg.index, seasonal_avg.values, color=colors, alpha=0.7)
        
        ax.set_xlabel('Season', fontsize=12)
        ax.set_ylabel('Average Energy Consumption (MW)', fontsize=12)
        ax.set_title('Average Seasonal Energy Consumption Pattern', fontsize=14, fontweight='bold')
        
        # Add value labels
        for bar, value in zip(bars, seasonal_avg.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
                   f'{value:.0f}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('images/seasonal_pattern.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("✓ Saved: images/seasonal_pattern.png")
        
        return fig
    
    def create_dashboard(self, feature_importance=None):
        """Create comprehensive dashboard of all visualizations"""
        print("\n" + "="*60)
        print("Creating Complete Dashboard")
        print("="*60)
        
        # Generate all plots
        self.plot_time_series_comparison()
        self.plot_scatter_actual_vs_predicted()
        self.plot_residuals()
        if feature_importance is not None:
            self.plot_feature_importance(feature_importance)
        self.plot_hourly_pattern()
        self.plot_weekly_pattern()
        self.plot_seasonal_pattern()
        
        print("\n" + "="*60)
        print("✅ All visualizations saved to 'images/' directory!")
        print("="*60)

if __name__ == "__main__":
    # Load test data and predictions
    # This would be called from the main training script
    print("Visualization module ready - will be called from main script")