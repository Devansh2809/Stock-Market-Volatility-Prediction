# Stock Volatility Prediction System

A machine learning system that predicts stock market volatility using custom implementations of classification algorithms and real-time market data. The project includes both model training capabilities and a Flask-based web interface for interactive stock analysis.

## Overview

This project analyzes S&P 500 stocks and external market indicators (gold prices) to classify volatility into three categories: Low, Medium, and High. The system implements custom machine learning algorithms from scratch, including Logistic Regression, CART Decision Trees, Random Forest, and Gradient Boosting.

## Features

- Custom implementations of four ML algorithms without relying on high-level sklearn estimators
- Real-time stock data fetching via Yahoo Finance API
- Technical indicator calculations (RSI, MACD, Bollinger Bands, Moving Averages)
- Interactive web dashboard for stock analysis and volatility prediction
- Comprehensive model evaluation with ROC-AUC curves and confusion matrices
- Historical price visualization with interactive Plotly charts

## Project Structure

```
ML_Proj/
├── app.py                      # Flask web application
├── notebook.ipynb              # Jupyter notebook with model training
├── requirements.txt            # Python dependencies
├── sp500_stock_data.csv        # S&P 500 historical data
├── gold_market_data.csv        # Gold market data
├── ml_preprocessed_data.csv    # Preprocessed training data
├── manual_random_forest_model.pkl  # Trained model
└── templates/
    └── index.html              # Web interface
```

## Installation

1. Clone or download this repository

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

Open and run the Jupyter notebook to train the models:

```bash
jupyter notebook notebook.ipynb
```

The notebook performs the following steps:

1. **Data Acquisition**: Fetches S&P 500 stock data and gold prices for the past 5 years
2. **Feature Engineering**: Calculates technical indicators (RSI, MACD, Bollinger Bands, Moving Averages)
3. **Preprocessing**: Standardizes volatility labels using z-scores
4. **Model Training**: Trains four custom ML algorithms:
   - Logistic Regression (One-vs-Rest)
   - CART Decision Tree
   - Random Forest
   - Gradient Boosting Decision Trees
5. **Model Evaluation**: Compares performance using accuracy, precision, recall, F1-score, and ROC-AUC
6. **Model Selection**: Saves the best-performing model for deployment

### Running the Web Application

After training the model, start the Flask web server:

```bash
python app.py
```

Access the application at `http://localhost:5000` in your web browser.

Enter a stock ticker symbol (e.g., AAPL, MSFT, GOOGL) to view:
- Current price and market statistics
- Technical indicators
- One-year price chart
- Volatility prediction (Low/Medium/High)
- Prediction confidence probabilities

## Model Architecture

### Custom Random Forest Classifier

The primary model uses a custom Random Forest implementation with the following characteristics:

- **Base Learners**: sklearn DecisionTreeClassifier with balanced class weights
- **Ensemble Size**: 150 trees
- **Max Depth**: 15 levels
- **Min Samples Split**: 130 samples
- **Feature Sampling**: Square root of total features per tree
- **Bootstrap Sampling**: With replacement for training diversity

### Feature Set

The model uses 13 features per prediction:

**Price Data**: Open, High, Low, Close, Volume  
**Technical Indicators**: MA_5, MA_20, RSI, MACD, BB_Upper, BB_Lower  
**External Factors**: Gold_Close, Gold_Return

### Volatility Classification

Volatility is labeled using z-score standardization per ticker:
- **Low (0)**: Z-score ≤ -0.5
- **Medium (1)**: -0.5 < Z-score ≤ 0.5
- **High (2)**: Z-score > 0.5

## Performance Metrics

The best-performing model (Manual Random Forest) achieves:
- Weighted F1-Score: Evaluated on held-out test data
- Multi-class ROC-AUC: One-vs-Rest approach
- Training Time: Approximately 2-3 minutes on standard hardware

Detailed performance metrics and comparative analysis are available in the notebook output.

## Technical Requirements

- Python 3.7+
- Flask for web server
- yfinance for real-time data
- pandas/numpy for data processing
- scikit-learn for utilities (not for main estimators)
- plotly for interactive visualizations
- beautifulsoup4 for web scraping

## Data Sources

- **Stock Data**: Yahoo Finance API via yfinance library
- **S&P 500 Tickers**: Scraped from SlickCharts
- **Gold Prices**: Yahoo Finance (Ticker: GC=F)

## Limitations

- Predictions are based on historical patterns and may not reflect future market conditions
- Model requires at least 30 days of historical data for accurate indicator calculations
- Real-time predictions depend on market data availability during trading hours

## Notes

- The model file `manual_random_forest_model.pkl` must exist before running the web application
- Run the notebook first to generate this file if it's missing
- Data files are generated automatically if not present in the project directory
