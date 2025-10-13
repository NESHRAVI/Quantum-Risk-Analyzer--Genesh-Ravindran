import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from datetime import datetime

# optional qnn imports for real-time predictions
try:
    import torch
    import torch.nn as nn
    from qiskit.circuit.library import ZZFeatureMap, TwoLocal
    from qiskit_machine_learning.neural_networks import EstimatorQNN
    from qiskit_machine_learning.connectors import TorchConnector
    QNN_AVAILABLE = True
except ImportError:
    QNN_AVAILABLE = False

# helper: read last updated timestamp
def get_last_updated(csv_path="data/stock_risk_analysis.csv"):
    try:
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            if "AsOf" in df.columns and not df.empty:
                return df["AsOf"].iloc[0]
    except Exception:
        pass
    return "Unknown"

# helper: ticker to company name mapping
@st.cache_data
def get_company_names():
    """Get ticker to company name mapping for S&P 500 stocks"""
    ticker_to_company = {
        # major tech companies
        "AAPL": "Apple", "MSFT": "Microsoft", "GOOGL": "Google", "GOOG": "Google",
        "AMZN": "Amazon", "META": "Meta", "NVDA": "NVIDIA", "TSLA": "Tesla",
        "NFLX": "Netflix", "ADBE": "Adobe", "CRM": "Salesforce", "ORCL": "Oracle",
        "INTC": "Intel", "AMD": "AMD", "CSCO": "Cisco", "AVGO": "Broadcom",
        "QCOM": "Qualcomm", "TXN": "Texas Instruments", "INTU": "Intuit",
        
        # financial
        "JPM": "JPMorgan", "BAC": "Bank of America", "WFC": "Wells Fargo",
        "GS": "Goldman Sachs", "MS": "Morgan Stanley", "C": "Citigroup",
        "AXP": "American Express", "BLK": "BlackRock", "SCHW": "Charles Schwab",
        "V": "Visa", "MA": "Mastercard", "PYPL": "PayPal", "BK": "Bank of New York Mellon",
        
        # healthcare
        "UNH": "UnitedHealth", "JNJ": "Johnson & Johnson", "PFE": "Pfizer",
        "ABBV": "AbbVie", "LLY": "Eli Lilly", "TMO": "Thermo Fisher", "ABT": "Abbott",
        "MRK": "Merck", "DHR": "Danaher", "BMY": "Bristol Myers", "AMGN": "Amgen",
        "GILD": "Gilead", "CVS": "CVS Health", "CI": "Cigna",
        
        # consumer
        "WMT": "Walmart", "HD": "Home Depot", "PG": "Procter & Gamble",
        "KO": "Coca-Cola", "PEP": "PepsiCo", "COST": "Costco", "MCD": "McDonald's",
        "NKE": "Nike", "SBUX": "Starbucks", "DIS": "Disney", "CMCSA": "Comcast",
        "LOW": "Lowe's", "TGT": "Target", "TJX": "TJX Companies",
        
        # energy
        "XOM": "Exxon Mobil", "CVX": "Chevron", "COP": "ConocoPhillips",
        "SLB": "Schlumberger", "EOG": "EOG Resources", "PSX": "Phillips 66",
        
        # industrial
        "BA": "Boeing", "CAT": "Caterpillar", "HON": "Honeywell", "UPS": "UPS",
        "GE": "General Electric", "MMM": "3M", "DE": "Deere", "LMT": "Lockheed Martin",
        "RTX": "Raytheon", "UNP": "Union Pacific", "GD": "General Dynamics",
        
        # telecom
        "T": "AT&T", "VZ": "Verizon", "TMUS": "T-Mobile",
        
        # other major companies
        "BRK.B": "Berkshire Hathaway", "BRKB": "Berkshire Hathaway", "SPY": "S&P 500 ETF",
        "IBM": "IBM", "F": "Ford", "GM": "General Motors"
    }
    return ticker_to_company

def search_ticker_by_name(search_term, available_tickers):
    """Search for ticker by company name or ticker symbol"""
    if not search_term:
        return None
    
    search_term = search_term.strip().upper()
    ticker_map = get_company_names()
    
    # direct ticker match
    if search_term in available_tickers:
        return search_term
    
    # search by company name (case-insensitive partial match)
    search_lower = search_term.lower()
    for ticker, company in ticker_map.items():
        if ticker in available_tickers:
            if search_lower in company.lower() or company.lower().startswith(search_lower):
                return ticker
    
    return None

# qnn integration functions
if QNN_AVAILABLE:
    class QRiskQNN(nn.Module):
        """Quantum Neural Network for risk trend prediction"""
        def __init__(self, n_qubits=4, reps=2):
            super().__init__()
            # increased repetitions for more expressiveness
            feature_map = ZZFeatureMap(n_qubits, reps=reps)
            ansatz = TwoLocal(n_qubits, rotation_blocks='ry', entanglement_blocks='cz', reps=reps)
            qnn = EstimatorQNN(
                circuit=feature_map.compose(ansatz),
                input_params=feature_map.parameters,
                weight_params=ansatz.parameters
            )
            self.q = TorchConnector(qnn)
            # added hidden layer for more capacity
            self.fc1 = nn.Linear(1, 4)
            self.fc2 = nn.Linear(4, 1)
            self.relu = nn.ReLU()
            self.sig = nn.Sigmoid()

        def forward(self, x):
            qout = self.q(x)
            h = self.relu(self.fc1(qout))
            out = self.sig(self.fc2(h))
            return out

    @st.cache_data
    def load_qnn_model(model_path="data/qnn_demo.pt"):
        """Load QNN model with caching"""
        if not os.path.exists(model_path):
            return None
        try:
            model = QRiskQNN()
            model.load_state_dict(torch.load(model_path, map_location="cpu"))
            model.eval()
            return model
        except Exception as e:
            st.error(f"Failed to load QNN model: {e}")
            return None

    def prepare_qnn_features(df: pd.DataFrame) -> np.ndarray:
        """Prepare features for QNN prediction"""
        vol = df["Volatility_%"].to_numpy(dtype=np.float32)
        logv = np.log1p(df["Avg_Volume"].clip(lower=0)).astype(np.float32)
        liq = df["Liquidity_Risk"].to_numpy(dtype=np.float32)
        score = df["Risk_Score"].to_numpy(dtype=np.float32)

        def norm(x):
            mu, sd = x.mean(), x.std() + 1e-6
            return (x - mu) / sd

        X = np.stack([norm(vol), norm(logv), norm(liq), norm(score)], axis=1)
        X = X * np.pi  # scale for quantum angles
        return X

    def predict_qnn_risk_realtime(df: pd.DataFrame, model_path="data/qnn_demo.pt") -> np.ndarray:
        """Generate real-time QNN predictions"""
        model = load_qnn_model(model_path)
        if model is None:
            return np.zeros(len(df))
        
        try:
            X = prepare_qnn_features(df)
            X_tensor = torch.tensor(X, dtype=torch.float32)
            
            with torch.no_grad():
                predictions = model(X_tensor).squeeze().numpy()
            
            return predictions
        except Exception as e:
            st.error(f"QNN prediction failed: {e}")
            return np.zeros(len(df))

# -----------------------------
# Streamlit page setup
# -----------------------------
st.set_page_config(
    page_title="Quantum Risk Analyzer",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional dark theme styling
st.markdown("""
    <style>
    /* Main background and text colors - Dark theme */
    .stApp {
        background-color: #000000;
        color: #ffffff;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #1a1a1a;
        border-right: 1px solid #333333;
        padding-top: 2rem;
    }
    
    [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    
    /* Sidebar headers */
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        font-weight: 500 !important;
        letter-spacing: -0.3px !important;
        margin-bottom: 1rem !important;
    }
    
    /* Headers - Keep default fonts */
    h1, h2, h3 {
        color: #ffffff !important;
        font-weight: 400 !important;
        letter-spacing: -0.5px;
    }
    
    h1 {
        font-size: 2.5rem !important;
        margin-bottom: 0.5rem !important;
        border-bottom: none !important;
        padding-bottom: 0.5rem;
        font-weight: 300 !important;
    }
    
    h2 {
        font-size: 1.8rem !important;
        margin-top: 2rem !important;
        margin-bottom: 1rem !important;
        font-weight: 400 !important;
    }
    
    h3 {
        font-size: 1.4rem !important;
        margin-top: 1.5rem !important;
        font-weight: 400 !important;
    }
    
    /* Body text - Just make it white and bold, don't change fonts */
    body, p, div, label {
        color: #ffffff !important;
        font-weight: 700 !important;
    }
    
    /* Dataframes */
    .dataframe {
        background-color: #0d0d0d !important;
        border: 1px solid #333333 !important;
    }
    
    .dataframe th {
        background-color: #1a1a1a !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        border-bottom: 2px solid #ffffff !important;
        font-family: 'Arial', 'Helvetica', sans-serif !important;
        font-size: 1rem !important;
    }
    
    .dataframe td {
        color: #ffffff !important;
        border-bottom: 1px solid #333333 !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-family: 'Georgia', 'Times New Roman', serif !important;
        font-size: 2rem !important;
        font-weight: 700 !important;
    }
    
    [data-testid="stMetricLabel"] {
        color: #cccccc !important;
        font-family: 'Arial', 'Helvetica', sans-serif !important;
        font-size: 0.95rem !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 700 !important;
    }
    
    /* Buttons */
    .stButton button {
        background-color: #2ecc71 !important;
        color: #000000 !important;
        border: 2px solid #27ae60 !important;
        font-family: 'Arial', 'Helvetica', sans-serif !important;
        font-weight: 700 !important;
        padding: 0.75rem 2.5rem !important;
        font-size: 1.1rem !important;
        letter-spacing: 1px;
        text-transform: uppercase;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(46, 204, 113, 0.3);
    }
    
    .stButton button:hover {
        background-color: #27ae60 !important;
        transform: translateY(-2px);
        box-shadow: 0 6px 8px rgba(46, 204, 113, 0.4);
    }
    
    /* Primary button (Analyze Portfolio) */
    .stButton button[kind="primary"] {
        background-color: #3498db !important;
        border: 2px solid #2980b9 !important;
        color: #ffffff !important;
        box-shadow: 0 4px 6px rgba(52, 152, 219, 0.4);
    }
    
    .stButton button[kind="primary"]:hover {
        background-color: #2980b9 !important;
        box-shadow: 0 6px 8px rgba(52, 152, 219, 0.5);
    }
    
    /* Input fields - Robinhood style */
    .stTextInput input, .stNumberInput input, .stSelectbox select {
        background-color: #1a1a1a !important;
        color: #ffffff !important;
        border: 1px solid #333333 !important;
        border-radius: 4px !important;
        font-weight: 400 !important;
        font-size: 0.95rem !important;
        padding: 0.75rem !important;
        transition: border-color 0.2s ease !important;
    }
    
    .stTextInput input:focus, .stNumberInput input:focus {
        border-color: #00C805 !important;
        outline: none !important;
        box-shadow: 0 0 0 1px #00C805 !important;
    }
    
    /* Success/Error/Warning messages */
    .stSuccess {
        background-color: #0d2818 !important;
        color: #ffffff !important;
        border-left: 4px solid #28a745 !important;
        font-weight: 700 !important;
    }
    
    .stError {
        background-color: #2d0d0d !important;
        color: #ffffff !important;
        border-left: 4px solid #dc3545 !important;
        font-weight: 700 !important;
    }
    
    .stWarning {
        background-color: #2d2410 !important;
        color: #ffffff !important;
        border-left: 4px solid #ffc107 !important;
        font-weight: 700 !important;
    }
    
    .stInfo {
        background-color: #0d1a2d !important;
        color: #ffffff !important;
        border-left: 4px solid #0066cc !important;
        font-weight: 700 !important;
    }
    
    /* Charts background */
    .js-plotly-plot {
        background-color: #0d0d0d !important;
    }
    
    /* Progress bar */
    .stProgress > div > div {
        background-color: #ffffff !important;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab"] {
        color: #ffffff !important;
        font-family: 'Arial', 'Helvetica', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1.05rem !important;
    }
    
    .stTabs [aria-selected="true"] {
        border-bottom: 3px solid #ffffff !important;
    }
    
    /* Slider - keep default styling */
    
    /* Download button */
    .stDownloadButton button {
        background-color: #9b59b6 !important;
        color: #ffffff !important;
        border: 2px solid #8e44ad !important;
        font-family: 'Arial', 'Helvetica', sans-serif !important;
        font-weight: 700 !important;
        padding: 0.75rem 2rem !important;
        font-size: 1rem !important;
        text-transform: uppercase;
        box-shadow: 0 4px 6px rgba(155, 89, 182, 0.3);
    }
    
    .stDownloadButton button:hover {
        background-color: #8e44ad !important;
        box-shadow: 0 6px 8px rgba(155, 89, 182, 0.4);
    }
    
    /* Checkbox */
    .stCheckbox label {
        color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
    }
    
    /* Caption text */
    .caption {
        color: #999999 !important;
        font-size: 0.85rem !important;
        font-style: normal !important;
        font-weight: 400 !important;
        line-height: 1.5 !important;
    }
    
    /* Sidebar text and labels */
    .css-1d391kg, .css-16huue1, .css-1kyxreq {
        font-weight: 700 !important;
    }
    
    /* Sidebar section spacing */
    [data-testid="stSidebar"] hr {
        margin: 2rem 0 !important;
        border-color: #333333 !important;
        opacity: 0.5 !important;
    }
    
    /* Sidebar subheaders */
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
        margin-top: 1.5rem !important;
        margin-bottom: 1rem !important;
    }
    
    /* Number input text */
    .stNumberInput label {
        font-weight: 500 !important;
        font-size: 0.9rem !important;
        letter-spacing: -0.2px !important;
        margin-bottom: 0.5rem !important;
    }
    
    /* Text input label */
    .stTextInput label {
        font-weight: 500 !important;
        font-size: 0.9rem !important;
        letter-spacing: -0.2px !important;
        margin-bottom: 0.5rem !important;
    }
    
    /* Selectbox label */
    .stSelectbox label {
        font-weight: 500 !important;
        font-size: 0.9rem !important;
        letter-spacing: -0.2px !important;
        margin-bottom: 0.5rem !important;
    }
    
    /* Slider label - keep default */
    
    /* Selectbox dropdown */
    [data-baseweb="select"] {
        background-color: #1a1a1a !important;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background-color: #1a1a1a !important;
        color: #ffffff !important;
    }
    </style>
""", unsafe_allow_html=True)

# Brand header with UCF logo and Robinhood-style font
col_logo, col_title = st.columns([1, 6])

with col_logo:
    try:
        st.image("C:/Users/genesh/Desktop/RISK ANALYZER/central_florida_knights_logo_secondary_2021_sportslogosnet-9445.png", 
                 width=80)
    except:
        pass  # If logo not found, just skip it

with col_title:
    st.markdown("""
        <div style="margin-bottom: 1rem; margin-top: 0;">
            <h1 style="font-family: 'Helvetica Neue', 'Helvetica', 'Arial', sans-serif !important; 
                       font-weight: 300 !important; 
                       font-size: 2.2rem !important; 
                       letter-spacing: -0.8px !important; 
                       color: #00C805 !important; 
                       margin-bottom: 0.3rem !important;
                       margin-top: 0.8rem !important;
                       border-bottom: none !important;
                       padding-bottom: 0 !important;
                       line-height: 1.2 !important;">
                Nesh Finance
            </h1>
            <p style=" 
                      font-weight: 300 !important; 
                      font-size: 1.1rem !important; 
                      color: #999999 !important; 
                      margin-top: 0 !important;
                      margin-bottom: 0 !important;
                      letter-spacing: -0.2px !important;
                      line-height: 1.3 !important;">
                Quantum Financial Risk Analyzer
            </p>
        </div>
    """, unsafe_allow_html=True)

last_updated = get_last_updated()
st.markdown(f"**Last Updated:** {last_updated}", unsafe_allow_html=True)

st.markdown('<p class="caption">Data via Yahoo Finance · Risk = Volatility × Liquidity_Risk · Liquidity_Risk = 1/log(AvgVolume+1)</p>', unsafe_allow_html=True)

# -----------------------------
# Load data
# -----------------------------
CSV_PATH = "data/stock_risk_analysis.csv"

if not os.path.exists(CSV_PATH):
    st.warning("No results found yet. Run `python analyzer.py` first to create data/stock_risk_analysis.csv.")
    st.stop()

try:
    df = pd.read_csv(CSV_PATH)
except Exception as e:
    st.error(f"Error reading {CSV_PATH}: {e}")
    st.stop()

if df.empty:
    st.warning("The dataset is empty. Run analyzer.py again.")
    st.stop()

# -----------------------------
# Sidebar filters + Dynamic Search
# -----------------------------
st.sidebar.header("Filters & Search")

# Risk score filter
min_risk = float(df["Risk_Score"].min())
max_risk = float(df["Risk_Score"].max())
risk_range = st.sidebar.slider("Risk Score Range", min_risk, max_risk, (min_risk, max_risk))

# enhanced search with company names
ticker_options = sorted(df["Ticker"].unique().tolist())
ticker_map = get_company_names()

# Create display options with company names
display_options = [""]
for ticker in ticker_options:
    if ticker in ticker_map:
        display_options.append(f"{ticker} - {ticker_map[ticker]}")
    else:
        display_options.append(ticker)

selected_display = st.sidebar.selectbox(
    "Search by Company Name or Ticker",
    options=display_options,
    index=0,
    help="Type a company name (e.g., Amazon, Apple, Tesla) or ticker symbol (e.g., AMZN, AAPL, TSLA)"
)

# Extract ticker from selection
if selected_display:
    selected_ticker = selected_display.split(" - ")[0] if " - " in selected_display else selected_display
else:
    selected_ticker = ""

# Alternative text input for flexible search
search_input = st.sidebar.text_input(
    "Or type to search:",
    placeholder="e.g., Amazon, AMZN, Tesla, TSLA",
    help="Search by company name or ticker symbol"
)

# If text input is used, override dropdown selection
if search_input:
    found_ticker = search_ticker_by_name(search_input, ticker_options)
    if found_ticker:
        selected_ticker = found_ticker
        st.sidebar.success(f"✓ Found: {found_ticker}" + (f" ({ticker_map.get(found_ticker, '')})" if found_ticker in ticker_map else ""))
    else:
        st.sidebar.warning(f"No match found for '{search_input}'")
        selected_ticker = ""

# -----------------------------
# QNN Controls
# -----------------------------
st.sidebar.header("Quantum Neural Network")
if QNN_AVAILABLE:
    if "QNN_Risk_Trend" in df.columns:
        st.sidebar.success("QNN predictions available in data")
        show_qnn = st.sidebar.checkbox("Show QNN Predictions", value=True)
    else:
        st.sidebar.warning("No QNN predictions in data")
        show_qnn = st.sidebar.checkbox("Generate Real-time QNN Predictions", value=False)
        
        if show_qnn:
            if st.sidebar.button("Generate QNN Predictions"):
                with st.spinner("Generating quantum predictions..."):
                    qnn_predictions = predict_qnn_risk_realtime(df)
                    df["QNN_Risk_Trend"] = qnn_predictions
                    st.sidebar.success(f"Generated {len(qnn_predictions)} QNN predictions")
                    st.rerun()
else:
    st.sidebar.error("❌ QNN dependencies not available")
    st.sidebar.caption("Install: pip install qiskit qiskit-machine-learning torch")
    show_qnn = False

# Filter by risk range
selected = df[(df["Risk_Score"] >= risk_range[0]) & (df["Risk_Score"] <= risk_range[1])]

# -----------------------------
# Display single-stock section
# -----------------------------
if selected_ticker:
    searched = df[df["Ticker"] == selected_ticker]
    if not searched.empty:
        st.subheader(f"Stock Details: {selected_ticker}")
        
        # Display columns based on QNN availability
        display_cols = ["Ticker", "Volatility_%", "Avg_Volume", "Liquidity_Risk", "Risk_Score"]
        if show_qnn and "QNN_Risk_Trend" in df.columns:
            display_cols.append("QNN_Risk_Trend")
        
        # Rename columns for better display
        display_df = searched[display_cols].copy()
        display_df.columns = ["Ticker", "Volatility %", "Avg Volume", "Liquidity Risk", "Risk Score"]
        if show_qnn and "QNN_Risk_Trend" in df.columns:
            display_df.columns = ["Ticker", "Volatility %", "Avg Volume", "Liquidity Risk", "Risk Score", "QNN Risk Trend"]
        
        st.dataframe(
            display_df,
            use_container_width=True
        )

        # Create columns for charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.plotly_chart(
                px.bar(
                    searched,
                    x="Ticker",
                    y="Volatility_%",
                    color="Volatility_%",
                    color_continuous_scale="Bluered_r",
                    title=f"{selected_ticker} Volatility (%)"
                ),
                use_container_width=True
            )
        
        with col2:
            if show_qnn and "QNN_Risk_Trend" in df.columns:
                st.plotly_chart(
                    px.bar(
                        searched,
                        x="Ticker",
                        y="QNN_Risk_Trend",
                        color="QNN_Risk_Trend",
                        color_continuous_scale="Viridis",
                        title=f"{selected_ticker} QNN Risk Trend (0-1)"
                    ),
                    use_container_width=True
                )
            else:
                st.info("Enable QNN predictions to see quantum risk trend")
    else:
        st.warning(f"No data found for ticker '{selected_ticker}'.")

# -----------------------------
# Charts
# -----------------------------
st.subheader("Risk Overview")

# Create columns based on QNN availability
if show_qnn and "QNN_Risk_Trend" in df.columns:
    col1, col2, col3 = st.columns(3)
else:
    col1, col2 = st.columns(2)

with col1:
    fig_scatter = px.scatter(
        selected,
        x="Volatility_%",
        y="Liquidity_Risk",
        size="Risk_Score",
        color="Risk_Score",
        hover_name="Ticker",
        color_continuous_scale="RdYlGn_r",
        title="Volatility vs Liquidity Risk"
    )

    # Highlight the selected stock on the scatter plot (optional visual cue)
    if selected_ticker and selected_ticker in selected["Ticker"].values:
        highlighted = selected[selected["Ticker"] == selected_ticker]
        fig_scatter.add_scatter(
            x=highlighted["Volatility_%"],
            y=highlighted["Liquidity_Risk"],
            mode="markers+text",
            text=highlighted["Ticker"],
            textposition="top center",
            marker=dict(size=25, color="blue", symbol="star"),
            name=f"{selected_ticker} (Selected)"
        )

    st.plotly_chart(fig_scatter, use_container_width=True)

with col2:
    fig_bar = px.bar(
        selected.sort_values("Risk_Score", ascending=False).head(15),
        x="Ticker",
        y="Risk_Score",
        color="Risk_Score",
        color_continuous_scale="RdYlGn_r",
        title="Top 15 Highest Risk Stocks"
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# QNN Visualization
if show_qnn and "QNN_Risk_Trend" in df.columns:
    with col3:
        fig_qnn = px.bar(
            selected.sort_values("QNN_Risk_Trend", ascending=False).head(15),
            x="Ticker",
            y="QNN_Risk_Trend",
            color="QNN_Risk_Trend",
            color_continuous_scale="Viridis",
            title="Top 15 QNN Risk Predictions"
        )
        st.plotly_chart(fig_qnn, use_container_width=True)

# QNN vs Traditional Risk Comparison
if show_qnn and "QNN_Risk_Trend" in df.columns:
    st.subheader("Quantum vs Traditional Risk Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_comparison = px.scatter(
            selected,
            x="Risk_Score",
            y="QNN_Risk_Trend",
            size="Volatility_%",
            color="Liquidity_Risk",
            hover_name="Ticker",
            color_continuous_scale="Plasma",
            title="Traditional Risk Score vs QNN Predictions"
        )
        st.plotly_chart(fig_comparison, use_container_width=True)
    
    with col2:
        # Correlation analysis
        correlation = selected["Risk_Score"].corr(selected["QNN_Risk_Trend"])
        st.metric("Risk Score vs QNN Correlation", f"{correlation:.3f}")
        
        # QNN insights
        high_qnn_risk = selected[selected["QNN_Risk_Trend"] > 0.7]
        st.write(f"**High QNN Risk Stocks (>0.7):** {len(high_qnn_risk)}")
        if len(high_qnn_risk) > 0:
            qnn_display = high_qnn_risk[["Ticker", "Risk_Score", "QNN_Risk_Trend"]].head(10).copy()
            qnn_display.columns = ["Ticker", "Risk Score", "QNN Risk Trend"]
            st.dataframe(
                qnn_display,
                use_container_width=True
            )

# -----------------------------
# Table view
# -----------------------------
st.subheader("Detailed Data")

# Display columns based on QNN availability
table_cols = ["Ticker", "Volatility_%", "Avg_Volume", "Liquidity_Risk", "Risk_Score"]
if show_qnn and "QNN_Risk_Trend" in df.columns:
    table_cols.append("QNN_Risk_Trend")

# Rename columns for better display
main_display_df = selected[table_cols].copy()
if show_qnn and "QNN_Risk_Trend" in df.columns:
    main_display_df.columns = ["Ticker", "Volatility %", "Avg Volume", "Liquidity Risk", "Risk Score", "QNN Risk Trend"]
else:
    main_display_df.columns = ["Ticker", "Volatility %", "Avg Volume", "Liquidity Risk", "Risk Score"]

st.dataframe(
    main_display_df,
    use_container_width=True
)

# -----------------------------
# portfolio projection mode
# -----------------------------
st.markdown("---")
st.header("Portfolio Projections & Investment Verdict")

# import projection module
try:
    from portfolio_projections import (
        get_price_history, get_latest_price,
        compute_returns_and_params, build_corr_matrix,
        simulate_portfolio_end, compute_liquidity_metrics,
        project_liquidity_score, compute_portfolio_liquidity_score,
        compute_weights_from_shares, generate_verdict,
        project_volatility_path, compute_qnn_risk_scores,
        compute_qnn_weighted_portfolio_risk, QNN_AVAILABLE as PROJ_QNN_AVAILABLE
    )
    PROJECTIONS_AVAILABLE = True
except ImportError:
    PROJECTIONS_AVAILABLE = False
    PROJ_QNN_AVAILABLE = False
    st.warning("portfolio projections module not available")

if PROJECTIONS_AVAILABLE:
    st.sidebar.markdown("---")
    st.sidebar.header("Projection Settings")
    
    # projection parameters
    projection_years = st.sidebar.slider("Projection Horizon (Years)", 1, 10, 5)
    n_simulations = st.sidebar.slider("Monte Carlo Simulations", 1000, 50000, 10000, step=1000)
    
    st.sidebar.subheader("Your Investment Preferences")
    st.sidebar.caption("Set your personal comfort levels - these are just guidelines")
    
    min_cagr_threshold = st.sidebar.number_input(
        "Minimum Yearly Growth I Want (%)",
        0.0, 50.0, 7.0, 0.5,
        help="How much profit per year you expect. 7% = $100 becomes $107 in a year"
    ) / 100
    
    max_neg_prob_threshold = st.sidebar.number_input(
        "Max Chance of Losing Money (%)",
        0.0, 100.0, 25.0, 1.0,
        help="How often you're OK with losing money. 25% = 1 in 4 years might lose"
    ) / 100
    
    min_liquidity_threshold = st.sidebar.number_input(
        "How Easy to Sell (0-100)",
        0.0, 100.0, 40.0, 5.0,
        help="Higher = easier to sell quickly. 40 = moderately easy, 80 = very easy"
    )
    
    # qnn integration controls
    st.sidebar.markdown("---")
    st.sidebar.subheader("AI Risk Scanner")
    st.sidebar.caption("Our quantum computer analyzes hidden risk patterns")
    
    if PROJ_QNN_AVAILABLE:
        use_qnn_analysis = st.sidebar.checkbox(
            "Use AI Risk Scanner",
            value=True,
            help="AI looks for risks that normal math might miss"
        )
        
        if use_qnn_analysis:
            max_qnn_risk_threshold = st.sidebar.number_input(
                "Max AI Risk I'm OK With (0-1)",
                0.0,
                1.0,
                0.7,
                0.05,
                help="0.3 = safe, 0.5 = moderate, 0.7 = higher risk. Think of it like a risk meter from 0-100%"
            )
        else:
            max_qnn_risk_threshold = 0.7
    else:
        use_qnn_analysis = False
        max_qnn_risk_threshold = 0.7
        st.sidebar.info("AI Risk Scanner Not Available - Need to install quantum computing libraries")
    
    # portfolio input section
    st.subheader("Build Your Portfolio")
    
    st.info("**Tip:** Use Correct Ticker Symbols (e.g., AAPL not appl, TSLA not tesla)")
    
    # ticker input
    portfolio_tickers = st.text_input(
        "Enter Tickers (Comma-Separated)",
        placeholder="e.g., AAPL, MSFT, GOOGL, AMZN",
        help="Enter S&P 500 ticker symbols - then enter shares below and click analyze"
    )
    
    if portfolio_tickers:
        # parse tickers
        tickers = [t.strip().upper() for t in portfolio_tickers.split(',') if t.strip()]
        
        if not tickers:
            st.error("Please Enter at Least One Ticker")
        else:
            st.info(f"Ready to Analyze {len(tickers)} Tickers: {', '.join(tickers)}")
            
            # shares input - always show after tickers entered
            st.subheader("Enter Shares for Each Ticker")
            shares_cols = st.columns(min(len(tickers), 4))
            
            shares_dict = {}
            for idx, ticker in enumerate(tickers):
                with shares_cols[idx % len(shares_cols)]:
                    shares = st.number_input(
                        f"{ticker} shares",
                        min_value=0,
                        value=10,
                        step=1,
                        key=f"shares_{ticker}"
                    )
                    shares_dict[ticker] = shares
            
            # run analysis button
            analyze_button = st.button("Analyze Portfolio", type="primary")
            
            if analyze_button:
                with st.spinner("Fetching Data and Running Simulations..."):
                    # fetch historical data
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    prices_dict = {}
                    mu_dict = {}
                    sigma_dict = {}
                    returns_dict = {}
                    liq_metrics_dict = {}
                    
                    for idx, ticker in enumerate(tickers):
                        status_text.text(f"Fetching {ticker}... ({idx+1}/{len(tickers)})")
                        progress_bar.progress((idx + 1) / len(tickers))
                        
                        try:
                            # get data
                            df_hist = get_price_history(ticker, period="5y")
                            
                            if df_hist.empty:
                                st.warning(f"No data for {ticker} - check ticker symbol")
                                continue
                            
                            # compute parameters
                            returns, mu, sigma = compute_returns_and_params(df_hist)
                            price = get_latest_price(ticker)
                            
                            if price > 0 and mu != 0 and sigma != 0:
                                prices_dict[ticker] = price
                                mu_dict[ticker] = mu
                                sigma_dict[ticker] = sigma
                                returns_dict[ticker] = returns
                                
                                # liquidity metrics
                                liq_metrics = compute_liquidity_metrics(df_hist)
                                liq_metrics_dict[ticker] = liq_metrics
                                
                                st.success(f"{ticker}: ${price:.2f} | Annual Return={mu:.2%} | Annual Volatility={sigma:.2%}")
                            else:
                                st.warning(f"Invalid data for {ticker}")
                        except Exception as e:
                            st.error(f"Error fetching {ticker}: {str(e)}")
                            continue
                    
                    status_text.empty()
                    progress_bar.empty()
                    
                    if not prices_dict:
                        st.error("No Valid Data Fetched for Any Ticker")
                    else:
                        # filter shares to only valid tickers
                        valid_shares = {t: shares_dict[t] for t in prices_dict.keys() if t in shares_dict}
                        
                        # build correlation matrix
                        corr_matrix = build_corr_matrix(returns_dict)
                        
                        # run monte carlo simulation
                        st.info(f"Running {n_simulations:,} Monte Carlo Simulations...")
                        sim_results = simulate_portfolio_end(
                            prices_dict,
                            mu_dict,
                            sigma_dict,
                            corr_matrix,
                            valid_shares,
                            float(projection_years),
                            n_simulations
                        )
                        
                        # compute liquidity scores
                        all_liq_metrics = list(liq_metrics_dict.values())
                        liq_scores = {}
                        for ticker, metrics in liq_metrics_dict.items():
                            score = project_liquidity_score(metrics, float(projection_years), all_liq_metrics)
                            liq_scores[ticker] = score
                        
                        # portfolio weights
                        weights = compute_weights_from_shares(prices_dict, valid_shares)
                        portfolio_liq_score = compute_portfolio_liquidity_score(liq_scores, weights)
                        
                        # quantum neural network analysis (if enabled)
                        qnn_risk_score = None
                        qnn_confidence = None
                        qnn_scores_per_ticker = {}
                        
                        if use_qnn_analysis and PROJ_QNN_AVAILABLE:
                            st.info("Computing Quantum Risk Predictions...")
                            
                            # compute qnn risk scores for each ticker
                            qnn_scores_per_ticker = compute_qnn_risk_scores(
                                list(prices_dict.keys()),
                                sigma_dict,
                                liq_metrics_dict,
                                model_path="data/qnn_demo.pt"
                            )
                            
                            # compute portfolio-level quantum risk
                            qnn_risk_score, qnn_confidence = compute_qnn_weighted_portfolio_risk(
                                qnn_scores_per_ticker,
                                weights
                            )
                            
                            st.success(f"Quantum Analysis Complete: Risk={qnn_risk_score:.2%}, Confidence={qnn_confidence:.2%}")
                        
                        # generate hybrid verdict (monte carlo + qnn)
                        verdict_metrics = {
                            'expected_cagr': sim_results['expected_cagr'],
                            'prob_negative': sim_results['prob_negative'],
                            'liquidity_score': portfolio_liq_score,
                            'qnn_risk_score': qnn_risk_score,
                            'qnn_confidence': qnn_confidence
                        }
                        verdict, reasons = generate_verdict(
                            verdict_metrics,
                            min_cagr_threshold,
                            max_neg_prob_threshold,
                            min_liquidity_threshold,
                            max_qnn_risk_threshold,
                            use_qnn_analysis
                        )
                        
                        # display results
                        st.success("Projection Complete!")
                        
                        # verdict badge
                        st.markdown("---")
                        if verdict == "YES":
                            st.success(f"## Investment Verdict: {verdict}")
                            st.info(f"**Reason:** {', '.join(reasons)}")
                        else:
                            st.error(f"## Investment Verdict: {verdict}")
                            st.warning(f"**Reasons:** {', '.join(reasons)}")
                        
                        # portfolio summary cards
                        st.markdown("---")
                        st.subheader(f"Portfolio Outlook ({projection_years} years)")
                        
                        # determine number of columns based on qnn availability
                        num_cols = 5 if (use_qnn_analysis and qnn_risk_score is not None) else 4
                        metric_cols = st.columns(num_cols)
                        
                        with metric_cols[0]:
                            st.metric(
                                "Expected CAGR",
                                f"{sim_results['expected_cagr']:.2%}",
                                delta=f"{sim_results['median_cagr']:.2%} Median"
                            )
                        
                        with metric_cols[1]:
                            st.metric(
                                "Downside Prob",
                                f"{sim_results['prob_negative']:.1%}",
                                delta=f"Threshold: {max_neg_prob_threshold:.0%}",
                                delta_color="inverse"
                            )
                        
                        with metric_cols[2]:
                            st.metric(
                                "Projected Volatility",
                                f"{sim_results['projected_vol']:.1%}",
                                help="Annualized portfolio volatility at horizon"
                            )
                        
                        with metric_cols[3]:
                            st.metric(
                                "Liquidity Score",
                                f"{portfolio_liq_score:.1f}/100",
                                delta=f"Threshold: {min_liquidity_threshold:.0f}"
                            )
                        
                        # add qnn metric if available
                        if use_qnn_analysis and qnn_risk_score is not None:
                            with metric_cols[4]:
                                qnn_color = "off" if qnn_risk_score <= max_qnn_risk_threshold else "inverse"
                                st.metric(
                                    "QNN Risk",
                                    f"{qnn_risk_score:.1%}",
                                    delta=f"{qnn_confidence:.1%} Confidence",
                                    help="Quantum neural network risk prediction"
                                )
                        
                        # var metrics and roi
                        st.markdown("---")
                        var_cols = st.columns(6)
                        
                        var_dollar = sim_results['pv_0'] * sim_results['var_5pct']
                        cvar_dollar = sim_results['pv_0'] * sim_results['cvar_5pct']
                        
                        # Calculate 5-year ROI based on expected CAGR
                        roi_5yr = ((1 + sim_results['expected_cagr']) ** 5) - 1
                        expected_value_5yr = sim_results['pv_0'] * (1 + roi_5yr)
                        profit_5yr = expected_value_5yr - sim_results['pv_0']
                        
                        with var_cols[0]:
                            st.metric("Initial Portfolio Value", f"${sim_results['pv_0']:,.0f}")
                        
                        with var_cols[1]:
                            st.metric(
                                "5-Year ROI", 
                                f"{roi_5yr:.1%}",
                                delta=f"+${profit_5yr:,.0f}",
                                help="Return on investment after 5 years based on your shares"
                            )
                        
                        with var_cols[2]:
                            st.metric(
                                "Expected Value (5 Years)", 
                                f"${expected_value_5yr:,.0f}",
                                help="Expected portfolio value after 5 years"
                            )
                        
                        with var_cols[3]:
                            st.metric("VaR (5%)", f"{sim_results['var_5pct']:.1%}", help="5th percentile return")
                        
                        with var_cols[4]:
                            st.metric("VaR (5%) in $", f"${var_dollar:,.0f}")
                        
                        with var_cols[5]:
                            st.metric("CVaR (5%)", f"{sim_results['cvar_5pct']:.1%}", help="Expected loss beyond VaR")
                        
                        # per-ticker breakdown
                        st.markdown("---")
                        st.subheader("Per-Ticker Metrics")
                        
                        ticker_data = []
                        for ticker in prices_dict.keys():
                            row = {
                                'Ticker': ticker,
                                'Shares': valid_shares[ticker],
                                'Price': f"${prices_dict[ticker]:.2f}",
                                'Value': f"${prices_dict[ticker] * valid_shares[ticker]:,.0f}",
                                'Weight': f"{weights[ticker]:.1%}",
                                'Annual Return': f"{mu_dict[ticker]:.2%}",
                                'Annual Volatility': f"{sigma_dict[ticker]:.2%}",
                                'Liquidity': f"{liq_scores[ticker]:.1f}"
                            }
                            
                            # add qnn score if available
                            if use_qnn_analysis and ticker in qnn_scores_per_ticker:
                                row['QNN Risk'] = f"{qnn_scores_per_ticker[ticker]:.2%}"
                            
                            ticker_data.append(row)
                        
                        ticker_df = pd.DataFrame(ticker_data)
                        st.dataframe(ticker_df, use_container_width=True)
                        
                        # visualizations
                        st.markdown("---")
                        st.subheader("Distribution Analysis")
                        
                        viz_cols = st.columns(2)
                        
                        with viz_cols[0]:
                            # return distribution
                            import plotly.figure_factory as ff
                            
                            fig_dist = ff.create_distplot(
                                [sim_results['returns'] * 100],
                                ['portfolio returns'],
                                bin_size=2.0,
                                show_rug=False
                            )
                            fig_dist.update_layout(
                                title=f"return distribution at {projection_years}y",
                                xaxis_title="return (%)",
                                yaxis_title="density",
                                showlegend=False
                            )
                            st.plotly_chart(fig_dist, use_container_width=True)
                        
                        with viz_cols[1]:
                            # volatility path
                            vol_path = project_volatility_path(
                                prices_dict,
                                mu_dict,
                                sigma_dict,
                                corr_matrix,
                                valid_shares,
                                projection_years,
                                min(n_simulations, 5000)
                            )
                            
                            vol_df = pd.DataFrame({
                                'year': list(vol_path.keys()),
                                'volatility': [v * 100 for v in vol_path.values()]
                            })
                            
                            fig_vol = px.line(
                                vol_df,
                                x='year',
                                y='volatility',
                                markers=True,
                                title=f"projected volatility path (1-{projection_years}y)"
                            )
                            fig_vol.update_layout(
                                xaxis_title="years",
                                yaxis_title="annualized volatility (%)"
                            )
                            st.plotly_chart(fig_vol, use_container_width=True)
                        
                        # liquidity trends
                        st.markdown("---")
                        st.subheader("Liquidity Analysis")
                        
                        liq_data = []
                        for ticker in prices_dict.keys():
                            metrics = liq_metrics_dict[ticker]
                            if metrics['has_data']:
                                current_log_adv = np.log(metrics['adv_252d'] + 1)
                                projected_log_adv = current_log_adv + metrics['trend_slope'] * projection_years * 252
                                
                                liq_data.append({
                                    'ticker': ticker,
                                    'current_adv': metrics['adv_252d'],
                                    'projected_adv': np.exp(projected_log_adv),
                                    'trend': metrics['trend_slope'],
                                    'score': liq_scores[ticker]
                                })
                        
                        if liq_data:
                            liq_plot_df = pd.DataFrame(liq_data)
                            
                            fig_liq = px.bar(
                                liq_plot_df,
                                x='ticker',
                                y='score',
                                color='score',
                                color_continuous_scale='viridis',
                                title=f"liquidity scores at {projection_years}y"
                            )
                            fig_liq.update_layout(yaxis_title="liquidity score (0-100)")
                            st.plotly_chart(fig_liq, use_container_width=True)
                        
                        # quantum neural network analysis visualization
                        if use_qnn_analysis and qnn_scores_per_ticker:
                            st.markdown("---")
                            st.subheader("Quantum Risk Analysis")
                            
                            qnn_viz_cols = st.columns(2)
                            
                            with qnn_viz_cols[0]:
                                # per-ticker qnn scores
                                qnn_df = pd.DataFrame([
                                    {'ticker': t, 'qnn_risk': s}
                                    for t, s in qnn_scores_per_ticker.items()
                                ])
                                qnn_df = qnn_df.sort_values('qnn_risk', ascending=False)
                                
                                fig_qnn = px.bar(
                                    qnn_df,
                                    x='ticker',
                                    y='qnn_risk',
                                    color='qnn_risk',
                                    color_continuous_scale='RdYlGn_r',
                                    title="quantum neural network risk predictions"
                                )
                                fig_qnn.update_layout(
                                    yaxis_title="qnn risk score (0-1)",
                                    yaxis_range=[0, 1]
                                )
                                
                                # add threshold line
                                fig_qnn.add_hline(
                                    y=max_qnn_risk_threshold,
                                    line_dash="dash",
                                    line_color="red",
                                    annotation_text="threshold"
                                )
                                
                                st.plotly_chart(fig_qnn, use_container_width=True)
                            
                            with qnn_viz_cols[1]:
                                # comparison: traditional risk vs qnn risk
                                comparison_df = pd.DataFrame([
                                    {
                                        'ticker': t,
                                        'traditional_risk': sigma_dict[t],
                                        'qnn_risk': qnn_scores_per_ticker[t],
                                        'weight': weights[t]
                                    }
                                    for t in prices_dict.keys()
                                ])
                                
                                fig_comp = px.scatter(
                                    comparison_df,
                                    x='traditional_risk',
                                    y='qnn_risk',
                                    size='weight',
                                    text='ticker',
                                    title="traditional volatility vs quantum risk",
                                    color='qnn_risk',
                                    color_continuous_scale='RdYlGn_r'
                                )
                                fig_comp.update_layout(
                                    xaxis_title="traditional volatility (σ)",
                                    yaxis_title="qnn risk score"
                                )
                                fig_comp.update_traces(textposition='top center')
                                
                                st.plotly_chart(fig_comp, use_container_width=True)
                            
                            # qnn insights
                            st.info(f"""
                            **Quantum Insights:**
                            - Portfolio quantum risk: **{qnn_risk_score:.2%}** (threshold: {max_qnn_risk_threshold:.0%})
                            - Model confidence: **{qnn_confidence:.2%}**
                            - Quantum circuit: 4 qubits, 2 entanglement layers
                            - Highest risk ticker: **{max(qnn_scores_per_ticker, key=qnn_scores_per_ticker.get)}** ({max(qnn_scores_per_ticker.values()):.2%})
                            - Lowest risk ticker: **{min(qnn_scores_per_ticker, key=qnn_scores_per_ticker.get)}** ({min(qnn_scores_per_ticker.values()):.2%})
                            """)
                        
                        # export data
                        st.markdown("---")
                        st.subheader("Export Results")
                        
                        # prepare export dataframe
                        export_data = []
                        for ticker in prices_dict.keys():
                            row = {
                                'ticker': ticker,
                                'shares': valid_shares[ticker],
                                'price': prices_dict[ticker],
                                'value': prices_dict[ticker] * valid_shares[ticker],
                                'weight': weights[ticker],
                                'mu_annual': mu_dict[ticker],
                                'sigma_annual': sigma_dict[ticker],
                                'liquidity_score': liq_scores[ticker],
                                'contrib_to_portfolio': weights[ticker] * sim_results['pv_0']
                            }
                            
                            # add qnn score if available
                            if use_qnn_analysis and ticker in qnn_scores_per_ticker:
                                row['qnn_risk_score'] = qnn_scores_per_ticker[ticker]
                            
                            export_data.append(row)
                        
                        # add portfolio summary row
                        portfolio_row = {
                            'ticker': 'PORTFOLIO',
                            'shares': sum(valid_shares.values()),
                            'price': None,
                            'value': sim_results['pv_0'],
                            'weight': 1.0,
                            'mu_annual': None,
                            'sigma_annual': None,
                            'liquidity_score': portfolio_liq_score,
                            'contrib_to_portfolio': sim_results['pv_0']
                        }
                        
                        # add portfolio-level qnn metrics
                        if use_qnn_analysis and qnn_risk_score is not None:
                            portfolio_row['qnn_risk_score'] = qnn_risk_score
                            portfolio_row['qnn_confidence'] = qnn_confidence
                        
                        export_data.append(portfolio_row)
                        
                        export_df = pd.DataFrame(export_data)
                        
                        # add projection results
                        export_df.loc[export_df['ticker'] == 'PORTFOLIO', 'expected_cagr'] = sim_results['expected_cagr']
                        export_df.loc[export_df['ticker'] == 'PORTFOLIO', 'median_cagr'] = sim_results['median_cagr']
                        export_df.loc[export_df['ticker'] == 'PORTFOLIO', 'var_5pct'] = sim_results['var_5pct']
                        export_df.loc[export_df['ticker'] == 'PORTFOLIO', 'prob_negative'] = sim_results['prob_negative']
                        export_df.loc[export_df['ticker'] == 'PORTFOLIO', 'projected_vol'] = sim_results['projected_vol']
                        export_df.loc[export_df['ticker'] == 'PORTFOLIO', 'verdict'] = verdict
                        
                        csv = export_df.to_csv(index=False)
                        
                        st.download_button(
                            label="Download Portfolio Analysis (CSV)",
                            data=csv,
                            file_name=f"portfolio_projection_{datetime.now().strftime('%Y%m%d')}.csv",
                            mime="text/csv"
)
