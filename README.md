# ⚡ AI-Powered Energy Consumption Forecasting System

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.0-orange.svg)](https://scikit-learn.org/)
[![Flask](https://img.shields.io/badge/Flask-2.3.0-green.svg)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 📌 Overview

An end-to-end **AI-powered system** that forecasts electricity consumption using **Machine Learning**. This project simulates real-world energy forecasting used by smart cities, power grids, and energy companies to optimize power generation and reduce waste.

### 🎯 Problem Being Solved

- **Unpredictable Energy Demand** → Power grid instability and blackouts
- **Energy Wastage** → High costs and carbon emissions  
- **Lack of Automation** → Manual, error-prone monitoring
- **Supply-Demand Mismatch** → Inefficient power generation

### 💡 Our Solution

An ML model that analyzes historical energy consumption patterns and predicts future demand with **high accuracy** (R² > 0.9), enabling:
- Better grid management
- Cost optimization
- Reduced carbon footprint
- Real-time decision making

## 🏭 Industry Relevance

This technology is used by:

| Industry | Application |
|----------|-------------|
| **Smart Cities** | Load balancing, peak demand management |
| **Electricity Boards** | Power generation planning |
| **Manufacturing** | Production scheduling |
| **Data Centers** | Cooling optimization (Google saved 40%!) |
| **Renewable Energy** | Grid integration |

### Companies Actively Hiring for Such Skills:

✅ Google  ✅ Microsoft  ✅ Tesla  ✅ Siemens  ✅ Schneider Electric  
✅ TCS  ✅ Infosys  ✅ Accenture  ✅ Tata Power  ✅ National Grid

## 🛠️ Tech Stack

| Category | Technologies |
|----------|--------------|
| **Language** | Python 3.8+ |
| **Data Processing** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Machine Learning** | Scikit-learn (Random Forest, Gradient Boosting) |
| **Model Deployment** | Flask, Joblib |
| **Development** | Jupyter, Git |

## 📊 Dataset

**Source:** PJM Hourly Energy Consumption Dataset  
**Size:** 35,040 hourly records (4 years)  
**Region:** PJM Interconnection (13 US states)  
**Range:** 2019-2022  

### Sample Data:
datetime energy_mw
2019-01-01 00:00:00 85234.56
2019-01-01 01:00:00 84567.23
2019-01-01 02:00:00 83234.89

## 🏗️ Project Architecture
┌─────────────────────────────────────────────────────────────┐
│ INPUT DATA LAYER │
│ Historical Energy Consumption (CSV) │
└─────────────────────┬───────────────────────────────────────┘
▼
┌─────────────────────────────────────────────────────────────┐
│ PREPROCESSING LAYER │
│ • Missing Value Handling • Outlier Removal │
│ • Resampling • Data Validation │
└─────────────────────┬───────────────────────────────────────┘
▼
┌─────────────────────────────────────────────────────────────┐
│ FEATURE ENGINEERING │
│ • Temporal Features (hour, day, month) │
│ • Cyclical Encoding (sin/cos transformation) │
│ • Lag Features (previous values) │
│ • Rolling Statistics (mean, std) │
└─────────────────────┬───────────────────────────────────────┘
▼
┌─────────────────────────────────────────────────────────────┐
│ MODEL TRAINING │
│ • Random Forest Regressor │
│ • Gradient Boosting │
│ • Time Series Cross-Validation │
└─────────────────────┬───────────────────────────────────────┘
▼
┌─────────────────────────────────────────────────────────────┐
│ PREDICTION & DEPLOYMENT │
│ • Flask REST API │
│ • Real-time predictions │
│ • Batch forecasting │
└─────────────────────────────────────────────────────────────┘
## 📁 Project Structure
AI-Energy-Forecasting/
│
├── data/ # Dataset directory
│ ├── raw/ # Raw downloaded data
│ └── processed/ # Cleaned & featured data
│
├── src/ # Source code
│ ├── data/ # Data loading scripts
│ ├── features/ # Feature engineering
│ ├── models/ # Training & prediction
│ └── visualization/ # Plotting utilities
│
├── models/ # Saved models
│ ├── energy_forecast_model.joblib
│ ├── scaler.joblib
│ └── feature_columns.joblib
│
├── images/ # Generated plots
├── outputs/ # Prediction outputs
├── app.py # Flask API
├── main.py # Main execution script
├── requirements.txt # Dependencies
└── README.md # Documentation
