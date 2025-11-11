import yfinance as yf
from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import plotly.graph_objs as go
import plotly.utils
import json
import os
import time
from sklearn.tree import DecisionTreeClassifier


class CARTNode:
    """Node class for CART decision tree"""
    def __init__(self, feature=None, threshold=None, left=None, right=None, 
                 value=None, probabilities=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.probabilities = probabilities

class CARTClassifier:
    """Custom CART classifier implementation"""
    def __init__(self, max_depth=10, min_samples_split=5):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None
        self.n_classes = None

    def _gini_impurity(self, y):
        if len(y) == 0:
            return 0.0
        counts = np.bincount(y, minlength=self.n_classes)
        probabilities = counts / len(y)
        return 1.0 - np.sum(probabilities ** 2)

    def _information_gain(self, parent, left, right):
        n = len(parent)
        n_left, n_right = len(left), len(right)
        parent_gini = self._gini_impurity(parent)
        left_gini = self._gini_impurity(left)
        right_gini = self._gini_impurity(right)
        weighted_gini = (n_left / n) * left_gini + (n_right / n) * right_gini
        return parent_gini - weighted_gini

    def _find_best_split(self, X, y):
        m, n = X.shape
        if m < self.min_samples_split:
            return None, None
        best_gain = 0.0
        best_feature_idx = None
        best_threshold = None
        for feature_idx in range(n):
            feature_values = X[:, feature_idx]
            unique_values = np.unique(feature_values)
            if len(unique_values) > 20:
                thresholds = np.percentile(feature_values, np.linspace(5, 95, 20))
            else:
                thresholds = unique_values[:-1]
            for threshold in thresholds:
                left_mask = feature_values < threshold
                y_left = y[left_mask]
                y_right = y[~left_mask]
                if len(y_left) == 0 or len(y_right) == 0:
                    continue
                gain = self._information_gain(y, y_left, y_right)
                if gain > best_gain:
                    best_gain = gain
                    best_feature_idx = feature_idx
                    best_threshold = threshold
        return best_feature_idx, best_threshold

    def _build_tree(self, X, y, depth=0):
        counts = np.bincount(y, minlength=self.n_classes)
        node_value = np.argmax(counts)
        node_probabilities = counts / len(y)
        if (depth >= self.max_depth or len(np.unique(y)) == 1 or len(y) < self.min_samples_split):
            return CARTNode(value=node_value, probabilities=node_probabilities)
        feature_idx, threshold = self._find_best_split(X, y)
        if feature_idx is None:
            return CARTNode(value=node_value, probabilities=node_probabilities)
        left_mask = X[:, feature_idx] < threshold
        if np.sum(left_mask) == 0 or np.sum(~left_mask) == 0:
            return CARTNode(value=node_value, probabilities=node_probabilities)
        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[~left_mask], y[~left_mask], depth + 1)
        return CARTNode(feature_idx, threshold, left_child, right_child)

    def fit(self, X, y):
        self.n_classes = len(np.unique(y))
        self.root = self._build_tree(X, y)
        return self

    def _predict_sample(self, x, node):
        if node.value is not None:
            return node.value
        if x[node.feature] < node.threshold:
            return self._predict_sample(x, node.left)
        else:
            return self._predict_sample(x, node.right)

    def _predict_proba_sample(self, x, node):
        if node.probabilities is not None:
            return node.probabilities
        if x[node.feature] < node.threshold:
            return self._predict_proba_sample(x, node.left)
        else:
            return self._predict_proba_sample(x, node.right)

    def predict(self, X):
        return np.array([self._predict_sample(x, self.root) for x in X])

    def predict_proba(self, X):
        return np.array([self._predict_proba_sample(x, self.root) for x in X])

class RandomForestClassifier:
    """Custom Random Forest classifier using sklearn DecisionTreeClassifier"""
    def __init__(self, n_trees=100, max_depth=15, min_samples_split=100, 
                 n_features=None, verbose=True):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.verbose = verbose
        self.trees = []
        self.feature_indices = []
        self.n_classes = None

    def _bootstrap_sample(self, X, y):
        n_samples = X.shape[0]
        indices = np.random.choice(n_samples, n_samples, replace=True)
        return X[indices], y[indices]

    def fit(self, X, y):
        n_samples, n_total_features = X.shape
        self.n_classes = len(np.unique(y))
        if self.n_features is None:
            self.n_features = max(1, int(np.sqrt(n_total_features)))
        self.trees = []
        self.feature_indices = []
        for i in range(self.n_trees):
            X_bootstrap, y_bootstrap = self._bootstrap_sample(X, y)
            feature_indices = np.random.choice(n_total_features, self.n_features, replace=False)
            self.feature_indices.append(feature_indices)
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                class_weight="balanced",
                max_features=None
            )
            tree.fit(X_bootstrap[:, feature_indices], y_bootstrap)
            self.trees.append(tree)
        return self

    def predict_proba(self, X):
        n_samples = X.shape[0]
        aggregated_probas = np.zeros((n_samples, self.n_classes))
        for tree, feature_indices in zip(self.trees, self.feature_indices):
            X_subset = X[:, feature_indices]
            tree_probas = tree.predict_proba(X_subset)
            if tree_probas.shape[1] != self.n_classes:
                full_probas = np.zeros((n_samples, self.n_classes))
                full_probas[:, tree.classes_] = tree_probas
                aggregated_probas += full_probas
            else:
                aggregated_probas += tree_probas
        return aggregated_probas / self.n_trees

    def predict(self, X):
        probas = self.predict_proba(X)
        return np.argmax(probas, axis=1)

# ===================================================================
# FLASK APP
# ===================================================================

app = Flask(__name__)

# --- Model Loading ---
# Use joblib to load the model, which is consistent with the notebook
model = None
try:
    model_path = "manual_random_forest_model.pkl"
    
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print("✓ Model loaded successfully!")
    else:
        print(f"✗ Model file ('{model_path}') not found. Please train and save it from the notebook.")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    print("  The web app will run but predictions will be unavailable.")

def get_stock_info(ticker):
    """Fetch comprehensive stock information and predict volatility"""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        
        # Fetch 1 year of data to have enough for indicator calculations
        hist = stock.history(period="1y")
        if hist.empty or len(hist) < 30: # Need at least ~30 days for indicators
            return None
        
        hist.reset_index(inplace=True)
        
        # --- Feature Engineering (Matching the Notebook) ---
        
        # 1. Moving Averages
        hist['MA_5'] = hist['Close'].rolling(window=5).mean()
        hist['MA_20'] = hist['Close'].rolling(window=20).mean()

        # 2. RSI
        def calculate_rsi(data, window=14):
            delta = data.diff()
            gain = delta.where(delta > 0, 0).rolling(window=window).mean()
            loss = -delta.where(delta < 0, 0).rolling(window=window).mean()
            rs = gain / loss.replace(0, np.nan)
            rsi = 100 - (100 / (1 + rs))
            return rsi.fillna(50)
        hist['RSI'] = calculate_rsi(hist['Close'])

        # 3. MACD
        exp1 = hist['Close'].ewm(span=12, adjust=False).mean()
        exp2 = hist['Close'].ewm(span=26, adjust=False).mean()
        hist['MACD'] = exp1 - exp2

        # 4. Bollinger Bands
        bb_window = 20
        hist['BB_Mid'] = hist['Close'].rolling(window=bb_window).mean()
        hist['BB_Std'] = hist['Close'].rolling(window=bb_window).std()
        hist['BB_Upper'] = hist['BB_Mid'] + 2 * hist['BB_Std']
        hist['BB_Lower'] = hist['BB_Mid'] - 2 * hist['BB_Std']
        
        # 5. Gold Data
        gold = yf.Ticker("GC=F").history(period="1y")
        if not gold.empty:
            gold.reset_index(inplace=True)
            gold_df = gold[['Date', 'Close']].rename(columns={'Close': 'Gold_Close'})
            gold_df['Gold_Return'] = gold_df['Gold_Close'].pct_change()
            
            # Merge gold data with stock history
            hist['Date'] = hist['Date'].dt.tz_localize(None)
            gold_df['Date'] = gold_df['Date'].dt.tz_localize(None)
            hist = pd.merge(hist, gold_df, on='Date', how='left').ffill()

        # Drop rows with NaNs from indicator calculations
        hist.dropna(inplace=True)
        if hist.empty:
            return None

        # --- Prediction ---
        prediction = None
        prediction_label = "Model Not Available"
        prediction_probabilities = None
        
        if model is not None and 'Gold_Return' in hist.columns:
            try:
                # Define features in the exact order the model was trained on
                features = [
                    'Open', 'High', 'Low', 'Close', 'Volume', 
                    'MA_5', 'MA_20', 'RSI', 'MACD', 
                    'BB_Upper', 'BB_Lower', 
                    'Gold_Close', 'Gold_Return'
                ]
                
                # Get the latest data row
                latest_data = hist.iloc[-1]
                feature_vector = latest_data[features].values.reshape(1, -1)
                
                # NO SCALING NEEDED for the manual random forest model
                
                # Make prediction
                pred = model.predict(feature_vector)[0]
                pred_proba = model.predict_proba(feature_vector)[0]
                
                prediction = int(pred)
                prediction_label = ['Low', 'Medium', 'High'][prediction]
                prediction_probabilities = {
                    'low': f"{pred_proba[0]*100:.1f}%",
                    'medium': f"{pred_proba[1]*100:.1f}%",
                    'high': f"{pred_proba[2]*100:.1f}%"
                }
            except Exception as e:
                print(f"Prediction error: {e}")
                prediction_label = "Prediction Error"

        # --- Prepare data for frontend ---
        latest_row = hist.iloc[-1]
        current_price = latest_row['Close']
        year_high = hist['High'].max()
        year_low = hist['Low'].min()
        avg_volume = hist['Volume'].mean()
        
        returns = hist['Close'].pct_change()
        volatility = returns.std() * np.sqrt(252)

        returns_1m = ((hist['Close'].iloc[-1] / hist['Close'].iloc[-21]) - 1) * 100 if len(hist) >= 21 else 0
        returns_3m = ((hist['Close'].iloc[-1] / hist['Close'].iloc[-63]) - 1) * 100 if len(hist) >= 63 else 0
        returns_1y = ((hist['Close'].iloc[-1] / hist['Close'].iloc[0]) - 1) * 100 if len(hist) > 1 else 0
        
        price_chart = create_price_chart(hist, ticker)
        
        market_cap = info.get('marketCap', 0)
        market_cap_str = "N/A"
        if market_cap:
            if market_cap >= 1e12: market_cap_str = f"${market_cap/1e12:.2f}T"
            elif market_cap >= 1e9: market_cap_str = f"${market_cap/1e9:.2f}B"
            elif market_cap >= 1e6: market_cap_str = f"${market_cap/1e6:.2f}M"
            else: market_cap_str = f"${market_cap:,.0f}"

        result = {
            'ticker': ticker.upper(),
            'company_name': info.get('longName', ticker),
            'current_price': round(current_price, 2),
            'year_high': round(year_high, 2),
            'year_low': round(year_low, 2),
            'avg_volume': f"{avg_volume:,.0f}",
            'market_cap': market_cap_str,
            'pe_ratio': round(info.get('trailingPE', 0), 2) if info.get('trailingPE') else 'N/A',
            'dividend_yield': f"{info.get('dividendYield', 0)*100:.2f}%" if info.get('dividendYield') else 'N/A',
            'beta': round(info.get('beta', 0), 2) if info.get('beta') else 'N/A',
            'volatility': f"{volatility*100:.2f}%",
            'returns_1m': f"{returns_1m:.2f}%",
            'returns_3m': f"{returns_3m:.2f}%",
            'returns_1y': f"{returns_1y:.2f}%",
            'prediction': prediction,
            'prediction_label': prediction_label,
            'prediction_probabilities': prediction_probabilities,
            'price_chart': price_chart,
            'sector': info.get('sector', 'N/A'),
            'industry': info.get('industry', 'N/A')
        }
        
        return result
        
    except Exception as e:
        print(f"Error in get_stock_info for {ticker}: {e}")
        return None

def create_price_chart(hist, ticker):
    """Create interactive price chart"""
    fig = go.Figure()
    
    dates = hist['Date'].dt.strftime('%Y-%m-%d').tolist()
    prices = hist['Close'].tolist()
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=prices,
        mode='lines',
        name='Close Price',
        line=dict(color='#1f77b4', width=2),
        hovertemplate='<b>Date</b>: %{x}<br><b>Price</b>: $%{y:.2f}<extra></extra>'
    ))
    
    max_idx = np.argmax(prices)
    min_idx = np.argmin(prices)
    
    fig.add_trace(go.Scatter(
        x=[dates[max_idx], dates[min_idx]],
        y=[prices[max_idx], prices[min_idx]],
        mode='markers+text',
        marker=dict(size=10, color=['green', 'red']),
        text=['High', 'Low'],
        textposition=['top center', 'bottom center'],
        name='Extremes',
        showlegend=False
    ))
    
    fig.update_layout(
        title=f'{ticker} - Price History (1 Year)',
        xaxis_title='Date',
        yaxis_title='Price (USD)',
        hovermode='x unified',
        template='plotly_white',
        height=450,
        margin=dict(l=50, r=50, t=50, b=50),
        xaxis=dict(
            rangeslider=dict(visible=False),
            type='category'
        )
    )
    
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    ticker = request.form.get('ticker', '').strip().upper()
    
    if not ticker:
        return jsonify({'error': 'Please enter a valid ticker symbol'})
    
    stock_data = get_stock_info(ticker)
    
    if stock_data is None:
        return jsonify({'error': f'Could not fetch data for ticker: {ticker}. Please check the symbol and try again.'})
    
    return jsonify(stock_data)

if __name__ == '__main__':
    print("\n" + "="*50)
    print("Stock Volatility Prediction Web App")
    print("="*50)
    if model is not None:
        print("Status: ✓ Model loaded - Predictions available")
    else:
        print("Status: ✗ Model not loaded - Run notebook first")
    print("URL: http://localhost:5000")
    print("="*50 + "\n")
    
    app.run(debug=True, port=5000)