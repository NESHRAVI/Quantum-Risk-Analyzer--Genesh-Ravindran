# Quantum Risk Analyzer

**Quantum Risk Analyzer** is a financial risk assessment tool that combines traditional portfolio analysis with quantum neural networks to provide smarter investment insights. Analyze S&P 500 stocks, run Monte Carlo simulations, and get AI-powered risk predictions through an intuitive web interface. Think of it as your personal financial analyst powered by quantum computing. This was my first time using Qiskit and I had so much fun coding this!

---

## Demo

### Portfolio Analysis in Action
**Search any S&P 500 stock and instantly view its volatility, liquidity risk, and quantum-predicted risk trends.** The dashboard provides visual breakdowns of individual stock performance with interactive charts.

![Portfolio Analysis Demo](demo2.gif)

---

### Monte Carlo Simulations & Projections
**Run thousands of financial scenarios to project your portfolio's future performance.** Set your investment horizon (1-10 years), define risk thresholds, and get a clear YES/NO investment verdict based on expected returns, downside probability, and quantum risk scores.

![Financial Scenarios Demo](demo1.gif)

---

## Features

- **Real-Time Stock Analysis** - Track volatility and liquidity risk for 500+ S&P 500 stocks
- **Quantum Neural Network** - AI-powered risk predictions using quantum computing circuits
- **Monte Carlo Simulations** - Run up to 50,000 scenarios to project portfolio performance
- **Portfolio Builder** - Enter your stocks and shares to get personalized investment verdicts
- **Interactive Visualizations** - Beautiful charts powered by Plotly
- **Risk Metrics** - VaR, CVaR, CAGR, volatility paths, and liquidity scores
- **Live Data** - Fetches latest market data via Yahoo Finance

---

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/quantum-risk-analyzer.git
cd quantum-risk-analyzer

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

---

## How to Use

1. **Explore Stocks** - Use the search bar to find companies by name or ticker (e.g., "Tesla" or "TSLA")
2. **View Risk Metrics** - See volatility percentages, liquidity risk, and quantum predictions
3. **Build Your Portfolio** - Enter your tickers and shares in the Portfolio Projections section
4. **Set Preferences** - Define your risk tolerance, minimum returns, and investment horizon
5. **Analyze** - Click "Analyze Portfolio" to get your personalized investment verdict
6. **Export Results** - Download your analysis as CSV for further review

---

## Tech Stack

- **Frontend:** Streamlit (Python)
- **Data Source:** Yahoo Finance API
- **Quantum Computing:** Qiskit, Qiskit Machine Learning
- **ML Framework:** PyTorch
- **Visualizations:** Plotly
- **Simulations:** NumPy, SciPy, Pandas

---

## What's Under the Hood?

### Traditional Risk Metrics
- **Volatility:** Annualized standard deviation of returns
- **Liquidity Risk:** Inverse log of average trading volume
- **Risk Score:** Volatility × Liquidity Risk

### Quantum Neural Network
- **4-qubit quantum circuit** with ZZ feature mapping
- **2 entanglement layers** for pattern recognition
- Trained on historical S&P 500 risk data
- Predicts non-linear risk patterns traditional models miss

### Monte Carlo Engine
- Simulates correlated stock movements
- Accounts for volatility clustering
- Projects liquidity degradation over time
- Generates distribution of possible outcomes

---

## Disclaimer

This tool is for educational and informational purposes only. **Not financial advice.** Always consult with a qualified financial advisor before making investment decisions. Past performance does not guarantee future results.

---

## Created By

**Genesh Ravindran**

Built with passion using quantum computing and modern financial modeling techniques.

---

## License

Open source. Feel free to explore, learn, and build upon this project!
