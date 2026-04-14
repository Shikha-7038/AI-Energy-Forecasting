"""
Flask API for Real-time Energy Consumption Predictions
Works with the model from our simplified pipeline
"""
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
import traceback
import re

app = Flask(__name__)
CORS(app)

print("="*60)
print("Loading AI Energy Forecasting Model...")
print("="*60)

# Load model and feature columns
try:
    model = joblib.load('models/energy_forecast_model.joblib')
    feature_columns = joblib.load('models/feature_columns.joblib')
    print("✓ Model loaded successfully!")
    print(f"✓ Model expects {len(feature_columns)} features")
except FileNotFoundError as e:
    print(f"❌ Error loading model: {e}")
    print("Please run 'python main.py' first to train the model")
    exit(1)

def parse_datetime(datetime_str):
    """
    Parse datetime from various formats
    Supports: '2024-01-15 14:00:00' and '2024-01-15T14:00:00'
    """
    # Replace 'T' with space if present
    datetime_str = datetime_str.replace('T', ' ')
    
    # Try different formats
    formats = [
        '%Y-%m-%d %H:%M:%S',
        '%Y-%m-%d %H:%M',
        '%Y-%m-%d %H:%M:%S.%f',
        '%Y/%m/%d %H:%M:%S',
        '%d-%m-%Y %H:%M:%S'
    ]
    
    for fmt in formats:
        try:
            return datetime.strptime(datetime_str, fmt)
        except ValueError:
            continue
    
    # If none worked, raise error
    raise ValueError(f"Unable to parse datetime: {datetime_str}")

def prepare_features(hour, day_of_week, month, lag_1h=50000, lag_24h=50000, 
                     lag_168h=50000, rolling_mean_24h=50000, rolling_std_24h=5000,
                     diff_1h=0, diff_24h=0):
    """
    Prepare features for prediction
    Uses default values for lag features (can be enhanced with historical data)
    """
    # Calculate derived features
    is_weekend = 1 if day_of_week >= 5 else 0
    
    # Cyclical features
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)
    day_sin = np.sin(2 * np.pi * day_of_week / 7)
    day_cos = np.cos(2 * np.pi * day_of_week / 7)
    
    # Create feature dictionary
    features = {
        'hour': hour,
        'day_of_week': day_of_week,
        'month': month,
        'is_weekend': is_weekend,
        'hour_sin': hour_sin,
        'hour_cos': hour_cos,
        'day_sin': day_sin,
        'day_cos': day_cos,
        'lag_1h': lag_1h,
        'lag_24h': lag_24h,
        'lag_168h': lag_168h,
        'rolling_mean_24h': rolling_mean_24h,
        'rolling_std_24h': rolling_std_24h,
        'diff_1h': diff_1h,
        'diff_24h': diff_24h
    }
    
    # Create array in correct order (matching training)
    feature_array = np.array([[features[col] for col in feature_columns]])
    
    return feature_array

@app.route('/')
def home():
    """Home page with interactive prediction interface"""
    return render_template_string('''
    <!DOCTYPE html>
    <html>
    <head>
        <title>⚡ AI Energy Forecasting System</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                padding: 20px;
            }
            
            .container {
                max-width: 800px;
                margin: 0 auto;
                background: white;
                border-radius: 20px;
                box-shadow: 0 20px 60px rgba(0,0,0,0.3);
                overflow: hidden;
            }
            
            .header {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 30px;
                text-align: center;
            }
            
            .header h1 {
                font-size: 2em;
                margin-bottom: 10px;
            }
            
            .header p {
                opacity: 0.9;
            }
            
            .content {
                padding: 30px;
            }
            
            .form-group {
                margin-bottom: 20px;
            }
            
            label {
                display: block;
                margin-bottom: 8px;
                font-weight: 600;
                color: #333;
            }
            
            input, select {
                width: 100%;
                padding: 12px;
                border: 2px solid #e0e0e0;
                border-radius: 8px;
                font-size: 16px;
                transition: border-color 0.3s;
            }
            
            input:focus, select:focus {
                outline: none;
                border-color: #667eea;
            }
            
            button {
                width: 100%;
                padding: 14px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border: none;
                border-radius: 8px;
                font-size: 16px;
                font-weight: 600;
                cursor: pointer;
                transition: transform 0.2s;
            }
            
            button:hover {
                transform: translateY(-2px);
            }
            
            .result {
                margin-top: 30px;
                padding: 20px;
                background: #f8f9fa;
                border-radius: 10px;
                display: none;
            }
            
            .result.show {
                display: block;
                animation: fadeIn 0.5s;
            }
            
            @keyframes fadeIn {
                from { opacity: 0; transform: translateY(20px); }
                to { opacity: 1; transform: translateY(0); }
            }
            
            .prediction-value {
                font-size: 2.5em;
                font-weight: bold;
                color: #667eea;
                text-align: center;
                margin: 20px 0;
            }
            
            .info-card {
                background: white;
                padding: 15px;
                border-radius: 8px;
                margin-top: 15px;
                border-left: 4px solid #667eea;
            }
            
            .stats {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
                gap: 15px;
                margin-top: 20px;
            }
            
            .stat-card {
                background: white;
                padding: 15px;
                border-radius: 8px;
                text-align: center;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }
            
            .stat-value {
                font-size: 1.5em;
                font-weight: bold;
                color: #667eea;
            }
            
            .error-message {
                background: #fee;
                border-left: 4px solid #f00;
                padding: 15px;
                margin-top: 20px;
                border-radius: 8px;
                color: #c00;
            }
            
            .footer {
                background: #f8f9fa;
                padding: 20px;
                text-align: center;
                color: #666;
                font-size: 0.9em;
            }
            
            @media (max-width: 600px) {
                .container {
                    margin: 10px;
                }
                .header h1 {
                    font-size: 1.5em;
                }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>⚡ AI Energy Forecasting System</h1>
                <p>Predict electricity consumption using machine learning</p>
            </div>
            
            <div class="content">
                <form id="predictionForm">
                    <div class="form-group">
                        <label>📅 Date & Time</label>
                        <input type="datetime-local" id="datetime" required>
                    </div>
                    
                    <button type="submit">🔮 Predict Energy Consumption</button>
                </form>
                
                <div id="result" class="result">
                    <h3>📊 Prediction Result</h3>
                    <div class="prediction-value" id="predictionValue">
                        --
                    </div>
                    
                    <div class="stats">
                        <div class="stat-card">
                            <div class="stat-value" id="hourStat">--</div>
                            <div>Hour of Day</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value" id="dayStat">--</div>
                            <div>Day of Week</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value" id="monthStat">--</div>
                            <div>Month</div>
                        </div>
                    </div>
                    
                    <div class="info-card">
                        <strong>💡 Insight:</strong>
                        <p id="insight"></p>
                    </div>
                </div>
                
                <div id="error" class="error-message" style="display:none;"></div>
            </div>
            
            <div class="footer">
                🏭 Industry-grade AI Model | Smart Grid Optimization | Carbon Reduction
            </div>
        </div>
        
        <script>
            const form = document.getElementById('predictionForm');
            const resultDiv = document.getElementById('result');
            const errorDiv = document.getElementById('error');
            
            form.addEventListener('submit', async (e) => {
                e.preventDefault();
                
                let datetime = document.getElementById('datetime').value;
                if (!datetime) {
                    showError('Please select date and time');
                    return;
                }
                
                // Convert to correct format (add :00 for seconds if needed)
                if (datetime.length === 16) {
                    datetime = datetime + ':00';
                }
                
                // Hide previous results
                resultDiv.classList.remove('show');
                errorDiv.style.display = 'none';
                
                // Show loading state
                const predictBtn = form.querySelector('button');
                const originalText = predictBtn.textContent;
                predictBtn.textContent = '⏳ Predicting...';
                predictBtn.disabled = true;
                
                try {
                    const response = await fetch('/predict', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({
                            datetime: datetime
                        })
                    });
                    
                    const data = await response.json();
                    
                    if (response.ok) {
                        // Display result
                        document.getElementById('predictionValue').innerHTML = 
                            `${data.predicted_energy_mw.toLocaleString()} <span style="font-size: 0.5em;">MW</span>`;
                        document.getElementById('hourStat').textContent = data.hour;
                        document.getElementById('dayStat').textContent = data.day_of_week;
                        document.getElementById('monthStat').textContent = data.month;
                        
                        // Generate insight
                        let insight = '';
                        const hour = data.hour;
                        
                        if (hour >= 9 && hour <= 11) {
                            insight = '🌅 Morning peak hour - Expect higher energy demand as offices and businesses open.';
                        } else if (hour >= 18 && hour <= 20) {
                            insight = '🌙 Evening peak hour - Residential consumption is at its highest.';
                        } else if (hour >= 23 || hour <= 5) {
                            insight = '🌃 Off-peak hours - Energy demand is lowest, good for maintenance.';
                        } else {
                            insight = '☀️ Normal operating hours - Moderate energy demand expected.';
                        }
                        
                        if (data.is_weekend) {
                            insight += ' 📅 Weekend pattern detected - Expect 15-20% lower consumption.';
                        }
                        
                        document.getElementById('insight').textContent = insight;
                        resultDiv.classList.add('show');
                    } else {
                        showError(data.error || 'Prediction failed');
                    }
                } catch (error) {
                    showError('Network error: ' + error.message);
                } finally {
                    predictBtn.textContent = originalText;
                    predictBtn.disabled = false;
                }
            });
            
            function showError(message) {
                errorDiv.textContent = '❌ ' + message;
                errorDiv.style.display = 'block';
                setTimeout(() => {
                    errorDiv.style.display = 'none';
                }, 5000);
            }
            
            // Set default datetime to now
            const now = new Date();
            now.setMinutes(0);
            const year = now.getFullYear();
            const month = String(now.getMonth() + 1).padStart(2, '0');
            const day = String(now.getDate()).padStart(2, '0');
            const hours = String(now.getHours()).padStart(2, '0');
            const datetimeStr = `${year}-${month}-${day}T${hours}:00`;
            document.getElementById('datetime').value = datetimeStr;
        </script>
    </body>
    </html>
    ''')

@app.route('/predict', methods=['POST'])
def predict():
    """Predict energy consumption for a given datetime"""
    try:
        data = request.get_json()
        
        if 'datetime' not in data:
            return jsonify({'error': 'Missing datetime field'}), 400
        
        # Parse datetime (handles both formats)
        try:
            dt = parse_datetime(data['datetime'])
        except ValueError as e:
            return jsonify({'error': f'Invalid datetime format: {str(e)}'}), 400
        
        # Prepare features
        features = prepare_features(
            hour=dt.hour,
            day_of_week=dt.weekday(),
            month=dt.month
        )
        
        # Make prediction
        prediction = model.predict(features)[0]
        
        # Get day name
        days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        months = ['January', 'February', 'March', 'April', 'May', 'June', 
                  'July', 'August', 'September', 'October', 'November', 'December']
        
        return jsonify({
            'datetime': dt.strftime('%Y-%m-%d %H:%M:%S'),
            'predicted_energy_mw': float(prediction),
            'hour': dt.hour,
            'day_of_week': days[dt.weekday()],
            'month': months[dt.month - 1],
            'is_weekend': dt.weekday() >= 5,
            'status': 'success'
        })
        
    except Exception as e:
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc(),
            'status': 'error'
        }), 500

@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """Predict for multiple hours"""
    try:
        data = request.get_json()
        
        if 'start_datetime' not in data or 'hours' not in data:
            return jsonify({'error': 'Missing start_datetime or hours'}), 400
        
        # Parse datetime
        try:
            start_dt = parse_datetime(data['start_datetime'])
        except ValueError as e:
            return jsonify({'error': f'Invalid datetime format: {str(e)}'}), 400
        
        hours = int(data['hours'])
        
        predictions = []
        for i in range(hours):
            current_dt = start_dt.replace(hour=(start_dt.hour + i) % 24)
            if i > 0 and current_dt.hour < start_dt.hour:
                current_dt = current_dt.replace(day=current_dt.day + 1)
            
            features = prepare_features(
                hour=current_dt.hour,
                day_of_week=current_dt.weekday(),
                month=current_dt.month
            )
            pred = model.predict(features)[0]
            
            predictions.append({
                'datetime': current_dt.strftime('%Y-%m-%d %H:%M:%S'),
                'predicted_energy_mw': float(pred)
            })
        
        return jsonify({
            'predictions': predictions,
            'total_hours': hours,
            'status': 'success'
        })
        
    except Exception as e:
        return jsonify({'error': str(e), 'status': 'error'}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': True,
        'features_expected': len(feature_columns),
        'timestamp': datetime.now().isoformat()
    })

@app.route('/model/info', methods=['GET'])
def model_info():
    """Get model information"""
    return jsonify({
        'model_type': 'RandomForestRegressor',
        'features': feature_columns,
        'num_features': len(feature_columns),
        'status': 'ready'
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Starting Energy Forecasting API Server")
    print("="*60)
    print(f"\n📍 Local URL: http://127.0.0.1:5000")
    print(f"📍 Network URL: http://localhost:5000")
    print(f"\n📡 Available endpoints:")
    print(f"   GET  /           - Web interface")
    print(f"   POST /predict    - Single prediction")
    print(f"   POST /predict/batch - Batch predictions")
    print(f"   GET  /health     - Health check")
    print(f"   GET  /model/info - Model information")
    print("\n💡 Press Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)