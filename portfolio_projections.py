"""
forward-looking portfolio projection engine
monte carlo simulations, liquidity forecasting, and investment verdicts
integrates quantum neural network risk predictions for hybrid analysis
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
from scipy import stats
import yfinance as yf
from datetime import datetime, timedelta

# optional qnn imports for quantum risk weighting
try:
    import torch
    import torch.nn as nn
    from qiskit.circuit.library import ZZFeatureMap, TwoLocal
    from qiskit_machine_learning.neural_networks import EstimatorQNN
    from qiskit_machine_learning.connectors import TorchConnector
    QNN_AVAILABLE = True
except ImportError:
    QNN_AVAILABLE = False


# quantum neural network for risk prediction
if QNN_AVAILABLE:
    class QRiskQNN(nn.Module):
        """quantum neural network for risk trend prediction"""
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


@dataclass
class PortfolioMetrics:
    """container for portfolio projection metrics"""
    expected_cagr: float
    median_cagr: float
    var_5pct: float
    cvar_5pct: float
    prob_negative: float
    projected_volatility: float
    liquidity_score: float
    verdict: str
    reasons: List[str]
    qnn_risk_score: Optional[float] = None
    qnn_confidence: Optional[float] = None


@dataclass
class TickerMetrics:
    """per-ticker projection metrics"""
    ticker: str
    shares: int
    current_price: float
    mu_annual: float
    sigma_annual: float
    liquidity_score: float
    expected_return: float
    contrib_to_risk: float


def load_qnn_model(model_path: str = "data/qnn_demo.pt"):
    """
    load trained qnn model for risk predictions
    
    args:
        model_path: path to saved model weights
        
    returns:
        loaded qnn model or None if unavailable
    """
    if not QNN_AVAILABLE:
        return None
    
    try:
        import os
        if not os.path.exists(model_path):
            print(f"WARNING: qnn model not found at {model_path}")
            return None
        
        model = QRiskQNN()
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        model.eval()
        print(f"Loaded qnn model from {model_path}")
        return model
    except Exception as e:
        print(f"Failed to load qnn model: {e}")
        return None


def prepare_qnn_features(
    volatility: float,
    volume: float,
    liquidity_risk: float,
    risk_score: float
) -> np.ndarray:
    """
    prepare single-ticker features for qnn prediction
    
    args:
        volatility: annualized volatility
        volume: average daily volume
        liquidity_risk: liquidity risk metric
        risk_score: composite risk score
        
    returns:
        normalized feature vector (1, 4) for qnn input
    """
    # convert to log scale for volume
    log_volume = np.log1p(max(volume, 0))
    
    # create feature vector
    features = np.array([volatility, log_volume, liquidity_risk, risk_score], dtype=np.float32)
    
    # normalize each feature (simple standardization)
    # note: in production, use training set statistics
    feature_means = np.array([0.3, 15.0, 0.1, 0.03], dtype=np.float32)
    feature_stds = np.array([0.15, 2.0, 0.05, 0.02], dtype=np.float32)
    
    features = (features - feature_means) / (feature_stds + 1e-6)
    
    # scale for quantum angles [-π, π]
    features = features * np.pi
    
    return features.reshape(1, 4)


def compute_qnn_risk_scores(
    tickers: List[str],
    sigma_dict: Dict[str, float],
    liq_metrics_dict: Dict[str, Dict],
    model_path: str = "data/qnn_demo.pt"
) -> Dict[str, float]:
    """
    compute qnn risk predictions for each ticker
    
    args:
        tickers: list of ticker symbols
        sigma_dict: annualized volatility per ticker
        liq_metrics_dict: liquidity metrics per ticker
        model_path: path to qnn model
        
    returns:
        dict of ticker -> qnn risk score (0-1, higher = riskier)
    """
    model = load_qnn_model(model_path)
    
    if model is None:
        print("WARNING: qnn not available, returning default scores")
        return {t: 0.5 for t in tickers}
    
    qnn_scores = {}
    
    for ticker in tickers:
        try:
            # get metrics
            volatility = sigma_dict.get(ticker, 0.2)
            liq_metrics = liq_metrics_dict.get(ticker, {})
            
            if not liq_metrics.get('has_data', False):
                qnn_scores[ticker] = 0.5  # neutral score if no data
                continue
            
            volume = liq_metrics.get('adv_252d', 1e6)
            amihud = liq_metrics.get('amihud_proxy', 0.001)
            
            # simple risk score proxy
            risk_score = volatility * amihud
            
            # prepare features
            X = prepare_qnn_features(volatility, volume, amihud, risk_score)
            X_tensor = torch.tensor(X, dtype=torch.float32)
            
            # predict
            with torch.no_grad():
                prediction = model(X_tensor).item()
            
            qnn_scores[ticker] = float(prediction)
            
        except Exception as e:
            print(f"QNN prediction failed for {ticker}: {e}")
            qnn_scores[ticker] = 0.5
    
    print(f"Computed qnn risk scores for {len(qnn_scores)} tickers")
    return qnn_scores


def get_price_history(ticker: str, period: str = "5y") -> pd.DataFrame:
    """fetch historical price data for a ticker"""
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        if not df.empty:
            print(f"Fetched {len(df)} days of data for {ticker}")
        else:
            print(f"No data returned for {ticker}")
        return df
    except Exception as e:
        print(f"Error fetching {ticker}: {e}")
        return pd.DataFrame()


def get_latest_price(ticker: str) -> float:
    """get current price for a ticker"""
    try:
        stock = yf.Ticker(ticker)
        data = stock.history(period="1d")
        if not data.empty:
            return float(data['Close'].iloc[-1])
        return 0.0
    except Exception:
        return 0.0


def compute_returns_and_params(df: pd.DataFrame) -> Tuple[pd.Series, float, float]:
    """
    compute daily log returns and estimate mu, sigma
    
    returns:
        returns_series: daily log returns
        mu_annual: annualized drift
        sigma_annual: annualized volatility
    """
    if df.empty or 'Close' not in df.columns:
        return pd.Series(dtype=float), 0.0, 0.0
    
    # daily log returns
    returns = np.log(df['Close'] / df['Close'].shift(1)).dropna()
    
    if len(returns) < 20:  # need minimum data
        return returns, 0.0, 0.0
    
    # annualize parameters
    mu_daily = returns.mean()
    sigma_daily = returns.std(ddof=1)
    
    mu_annual = mu_daily * 252
    sigma_annual = sigma_daily * np.sqrt(252)
    
    return returns, mu_annual, sigma_annual


def build_corr_matrix(returns_dict: Dict[str, pd.Series]) -> np.ndarray:
    """
    build correlation matrix from aligned returns
    
    args:
        returns_dict: dict of ticker -> returns series
        
    returns:
        correlation matrix as numpy array
    """
    if not returns_dict:
        return np.array([[1.0]])
    
    # align all series by date
    df = pd.DataFrame(returns_dict)
    df = df.dropna()
    
    if df.empty or len(df) < 20:
        # return identity if insufficient data
        n = len(returns_dict)
        return np.eye(n)
    
    corr_matrix = df.corr().values
    
    # ensure positive semi-definite
    eigenvalues = np.linalg.eigvals(corr_matrix)
    if np.any(eigenvalues < -1e-10):
        # fix by adding small diagonal
        corr_matrix = corr_matrix + np.eye(len(corr_matrix)) * 1e-6
    
    return corr_matrix


def simulate_portfolio_end(
    prices: Dict[str, float],
    mu: Dict[str, float],
    sigma: Dict[str, float],
    corr: np.ndarray,
    shares: Dict[str, int],
    years: float,
    n_sims: int = 10000
) -> Dict:
    """
    monte carlo simulation of portfolio value at horizon
    
    uses correlated geometric brownian motion:
    S_T = S_0 * exp((mu - 0.5*sigma^2)*T + L*Z*sigma*sqrt(T))
    
    args:
        prices: current prices per ticker
        mu: annualized drift per ticker
        sigma: annualized vol per ticker
        corr: correlation matrix
        shares: number of shares per ticker
        years: time horizon
        n_sims: number of simulations
        
    returns:
        dict with simulated returns, statistics, and distributions
    """
    tickers = list(prices.keys())
    n_assets = len(tickers)
    
    if n_assets == 0:
        return {
            'returns': np.array([]),
            'values': np.array([]),
            'expected_cagr': 0.0,
            'median_cagr': 0.0,
            'var_5pct': 0.0,
            'cvar_5pct': 0.0,
            'prob_negative': 0.0,
            'projected_vol': 0.0
        }
    
    # initial portfolio value
    pv_0 = sum(prices[t] * shares[t] for t in tickers)
    
    if pv_0 == 0:
        return {
            'returns': np.zeros(n_sims),
            'values': np.zeros(n_sims),
            'expected_cagr': 0.0,
            'median_cagr': 0.0,
            'var_5pct': 0.0,
            'cvar_5pct': 0.0,
            'prob_negative': 0.0,
            'projected_vol': 0.0
        }
    
    # extract parameters
    mu_vec = np.array([mu[t] for t in tickers])
    sigma_vec = np.array([sigma[t] for t in tickers])
    shares_vec = np.array([shares[t] for t in tickers])
    prices_vec = np.array([prices[t] for t in tickers])
    
    # cholesky decomposition of correlation matrix
    try:
        L = np.linalg.cholesky(corr)
    except np.linalg.LinAlgError:
        # fallback to eigenvalue decomposition if cholesky fails
        eigenvalues, eigenvectors = np.linalg.eigh(corr)
        eigenvalues = np.maximum(eigenvalues, 1e-10)  # ensure positive
        L = eigenvectors @ np.diag(np.sqrt(eigenvalues))
    
    # generate correlated random shocks
    Z = np.random.standard_normal((n_sims, n_assets))
    correlated_Z = Z @ L.T  # (n_sims, n_assets)
    
    # gbm simulation
    drift = (mu_vec - 0.5 * sigma_vec**2) * years
    diffusion = sigma_vec * np.sqrt(years) * correlated_Z
    
    # simulated prices at horizon
    price_ratios = np.exp(drift + diffusion)  # (n_sims, n_assets)
    simulated_prices = prices_vec * price_ratios
    
    # portfolio values
    simulated_values = simulated_prices @ shares_vec  # (n_sims,)
    
    # returns
    portfolio_returns = (simulated_values / pv_0) - 1.0
    
    # cagr
    cagrs = (simulated_values / pv_0) ** (1.0 / years) - 1.0
    
    # statistics
    expected_cagr = np.mean(cagrs)
    median_cagr = np.median(cagrs)
    var_5pct = np.percentile(portfolio_returns, 5)
    
    # conditional value at risk (expected loss beyond var)
    var_mask = portfolio_returns <= var_5pct
    cvar_5pct = np.mean(portfolio_returns[var_mask]) if var_mask.any() else var_5pct
    
    prob_negative = np.mean(portfolio_returns < 0)
    projected_vol = np.std(cagrs, ddof=1)
    
    return {
        'returns': portfolio_returns,
        'values': simulated_values,
        'cagrs': cagrs,
        'expected_cagr': expected_cagr,
        'median_cagr': median_cagr,
        'var_5pct': var_5pct,
        'cvar_5pct': cvar_5pct,
        'prob_negative': prob_negative,
        'projected_vol': projected_vol,
        'pv_0': pv_0
    }


def compute_liquidity_metrics(df: pd.DataFrame) -> Dict:
    """
    compute liquidity metrics: dollar volume, trend, amihud proxy
    
    args:
        df: dataframe with Close, Volume columns
        
    returns:
        dict with adv, trend, illiquidity metrics
    """
    if df.empty or 'Close' not in df.columns or 'Volume' not in df.columns:
        return {
            'adv_63d': 0.0,
            'adv_252d': 0.0,
            'trend_slope': 0.0,
            'amihud_proxy': 1.0,
            'has_data': False
        }
    
    # dollar average daily volume
    dollar_volume = df['Close'] * df['Volume']
    
    adv_63d = dollar_volume.tail(63).median() if len(dollar_volume) >= 63 else dollar_volume.median()
    adv_252d = dollar_volume.tail(252).median() if len(dollar_volume) >= 252 else dollar_volume.median()
    
    # trend: linear regression on log(adv) vs time
    recent_data = dollar_volume.tail(252).dropna()
    if len(recent_data) >= 60:
        log_adv = np.log(recent_data + 1)  # +1 to avoid log(0)
        x = np.arange(len(log_adv))
        
        # simple linear regression
        slope, intercept = np.polyfit(x, log_adv, 1)
        trend_slope = slope
    else:
        trend_slope = 0.0
    
    # amihud illiquidity proxy: |return| / dollar_volume
    returns = df['Close'].pct_change().abs()
    illiquidity = (returns / dollar_volume).replace([np.inf, -np.inf], np.nan)
    amihud_proxy = illiquidity.tail(63).median() if len(illiquidity) >= 63 else 0.0
    
    return {
        'adv_63d': float(adv_63d),
        'adv_252d': float(adv_252d),
        'trend_slope': float(trend_slope),
        'amihud_proxy': float(amihud_proxy) if not np.isnan(amihud_proxy) else 1.0,
        'has_data': True
    }


def project_liquidity_score(
    liq_metrics: Dict,
    years: float,
    all_metrics: Optional[List[Dict]] = None
) -> float:
    """
    project liquidity score (0-100) at horizon
    
    score = 0.5 * adv_percentile + 0.3 * trend_percentile + 0.2 * (1 - illiq_percentile)
    
    args:
        liq_metrics: liquidity metrics for this ticker
        years: projection horizon
        all_metrics: list of all tickers' metrics for percentile calculation
        
    returns:
        liquidity score 0-100
    """
    if not liq_metrics['has_data']:
        return 0.0
    
    # project log(adv) forward
    current_log_adv = np.log(liq_metrics['adv_252d'] + 1)
    projected_log_adv = current_log_adv + liq_metrics['trend_slope'] * years * 252
    projected_adv = np.exp(projected_log_adv)
    
    # if no comparison data, use simple scoring
    if all_metrics is None or len(all_metrics) <= 1:
        # normalize individually
        adv_score = min(np.log10(projected_adv + 1) / 10, 1.0) * 100
        trend_score = (1 + np.tanh(liq_metrics['trend_slope'] * 1000)) / 2 * 100
        illiq_score = (1 - min(liq_metrics['amihud_proxy'] * 1000, 1.0)) * 100
    else:
        # percentile-based scoring
        all_advs = [np.exp(np.log(m['adv_252d'] + 1) + m['trend_slope'] * years * 252) 
                   for m in all_metrics if m['has_data']]
        all_trends = [m['trend_slope'] for m in all_metrics if m['has_data']]
        all_illiqs = [m['amihud_proxy'] for m in all_metrics if m['has_data']]
        
        if all_advs:
            adv_percentile = stats.percentileofscore(all_advs, projected_adv, kind='rank') / 100
        else:
            adv_percentile = 0.5
            
        if all_trends:
            trend_percentile = stats.percentileofscore(all_trends, liq_metrics['trend_slope'], kind='rank') / 100
        else:
            trend_percentile = 0.5
            
        if all_illiqs:
            illiq_percentile = stats.percentileofscore(all_illiqs, liq_metrics['amihud_proxy'], kind='rank') / 100
        else:
            illiq_percentile = 0.5
        
        adv_score = adv_percentile * 100
        trend_score = trend_percentile * 100
        illiq_score = (1 - illiq_percentile) * 100
    
    # weighted combination
    score = 0.5 * adv_score + 0.3 * trend_score + 0.2 * illiq_score
    
    return float(np.clip(score, 0, 100))


def compute_portfolio_liquidity_score(
    scores: Dict[str, float],
    weights: Dict[str, float]
) -> float:
    """
    compute weighted average liquidity score for portfolio
    
    args:
        scores: liquidity scores per ticker
        weights: portfolio weights per ticker
        
    returns:
        portfolio liquidity score 0-100
    """
    if not scores or not weights:
        return 0.0
    
    total_weight = sum(weights.values())
    if total_weight == 0:
        return 0.0
    
    weighted_score = sum(scores.get(t, 0) * weights.get(t, 0) for t in scores.keys())
    
    return weighted_score / total_weight


def compute_weights_from_shares(
    prices: Dict[str, float],
    shares: Dict[str, int]
) -> Dict[str, float]:
    """
    compute portfolio weights from shares and prices
    
    args:
        prices: current prices per ticker
        shares: number of shares per ticker
        
    returns:
        dict of weights (sum to 1.0)
    """
    values = {t: prices[t] * shares[t] for t in prices.keys()}
    total_value = sum(values.values())
    
    if total_value == 0:
        return {t: 0.0 for t in prices.keys()}
    
    weights = {t: values[t] / total_value for t in prices.keys()}
    return weights


def compute_qnn_weighted_portfolio_risk(
    qnn_scores: Dict[str, float],
    weights: Dict[str, float]
) -> Tuple[float, float]:
    """
    compute quantum-weighted portfolio risk score and confidence
    
    uses qnn predictions to weight portfolio risk, giving more
    importance to high-confidence quantum predictions
    
    args:
        qnn_scores: qnn risk predictions per ticker (0-1)
        weights: portfolio weights per ticker
        
    returns:
        tuple of (weighted_risk_score, confidence_score)
    """
    if not qnn_scores or not weights:
        return 0.5, 0.0
    
    # weighted average of qnn risk scores
    weighted_risk = sum(
        qnn_scores.get(t, 0.5) * weights.get(t, 0)
        for t in weights.keys()
    )
    
    # confidence based on variance in predictions
    # low variance = high confidence that qnn sees consistent risk
    risk_values = [qnn_scores.get(t, 0.5) for t in weights.keys()]
    risk_variance = np.var(risk_values)
    
    # high confidence when variance is low
    # map variance [0, 0.25] to confidence [1.0, 0.0]
    confidence = 1.0 - min(risk_variance / 0.25, 1.0)
    
    return float(weighted_risk), float(confidence)


def generate_verdict(
    metrics: Dict,
    min_cagr: float = 0.07,
    max_neg_prob: float = 0.25,
    min_liquidity_score: float = 40.0,
    max_qnn_risk: float = 0.7,
    use_qnn: bool = False
) -> Tuple[str, List[str]]:
    """
    generate hybrid investment verdict based on traditional + quantum thresholds
    
    combines monte carlo projections with quantum neural network risk analysis
    for a comprehensive investment decision
    
    args:
        metrics: portfolio projection metrics (including optional qnn_risk_score)
        min_cagr: minimum expected cagr threshold
        max_neg_prob: maximum probability of negative return
        min_liquidity_score: minimum liquidity score
        max_qnn_risk: maximum acceptable qnn risk score (0-1)
        use_qnn: whether to include qnn analysis in verdict
        
    returns:
        tuple of (verdict, reasons)
    """
    reasons = []
    
    # traditional monte carlo checks
    cagr_pass = metrics['expected_cagr'] >= min_cagr
    if not cagr_pass:
        reasons.append(f"expected cagr {metrics['expected_cagr']:.1%} < {min_cagr:.1%}")
    
    prob_pass = metrics['prob_negative'] <= max_neg_prob
    if not prob_pass:
        reasons.append(f"downside prob {metrics['prob_negative']:.1%} > {max_neg_prob:.1%}")
    
    liq_pass = metrics.get('liquidity_score', 0) >= min_liquidity_score
    if not liq_pass:
        reasons.append(f"liquidity score {metrics.get('liquidity_score', 0):.1f} < {min_liquidity_score:.1f}")
    
    # quantum neural network check (if enabled)
    qnn_pass = True
    if use_qnn and 'qnn_risk_score' in metrics and metrics['qnn_risk_score'] is not None:
        qnn_risk = metrics['qnn_risk_score']
        qnn_confidence = metrics.get('qnn_confidence', 0.0)
        
        qnn_pass = qnn_risk <= max_qnn_risk
        
        if not qnn_pass:
            confidence_str = f"confidence: {qnn_confidence:.1%}" if qnn_confidence > 0 else ""
            reasons.append(f"qnn risk {qnn_risk:.1%} > {max_qnn_risk:.1%} {confidence_str}".strip())
        
        # add qnn insight if high confidence
        if qnn_confidence > 0.7 and qnn_risk < 0.3:
            reasons.append(f"QNN detected low risk pattern (confidence: {qnn_confidence:.1%})")
        elif qnn_confidence > 0.7 and qnn_risk > 0.7:
            reasons.append(f"QNN detected high risk pattern (confidence: {qnn_confidence:.1%})")
    
    # final verdict: all checks must pass
    if use_qnn:
        all_pass = cagr_pass and prob_pass and liq_pass and qnn_pass
    else:
        all_pass = cagr_pass and prob_pass and liq_pass
    
    if all_pass:
        verdict = "YES"
        if use_qnn and metrics.get('qnn_confidence', 0) > 0.5:
            reasons = [f"all criteria met (quantum-validated, confidence: {metrics.get('qnn_confidence', 0):.1%})"]
        else:
            reasons = ["all criteria met"]
    else:
        verdict = "NO"
    
    return verdict, reasons


def project_volatility_path(
    prices: Dict[str, float],
    mu: Dict[str, float],
    sigma: Dict[str, float],
    corr: np.ndarray,
    shares: Dict[str, int],
    max_years: int = 10,
    n_sims: int = 5000
) -> Dict[int, float]:
    """
    compute projected portfolio volatility for multiple horizons
    
    args:
        prices, mu, sigma, corr, shares: portfolio parameters
        max_years: maximum horizon
        n_sims: simulations per horizon
        
    returns:
        dict of year -> projected annualized volatility
    """
    vol_path = {}
    
    for year in range(1, max_years + 1):
        result = simulate_portfolio_end(
            prices, mu, sigma, corr, shares, float(year), n_sims
        )
        vol_path[year] = result['projected_vol']
    
    return vol_path


# unit tests
def test_mc_shapes_and_monotonicity():
    """test that monte carlo outputs have correct shapes and scaling"""
    prices = {'AAPL': 150.0, 'MSFT': 300.0}
    mu = {'AAPL': 0.10, 'MSFT': 0.12}
    sigma = {'AAPL': 0.25, 'MSFT': 0.28}
    corr = np.array([[1.0, 0.5], [0.5, 1.0]])
    shares_small = {'AAPL': 10, 'MSFT': 5}
    shares_large = {'AAPL': 100, 'MSFT': 50}
    
    result_small = simulate_portfolio_end(prices, mu, sigma, corr, shares_small, 5.0, 1000)
    result_large = simulate_portfolio_end(prices, mu, sigma, corr, shares_large, 5.0, 1000)
    
    assert len(result_small['returns']) == 1000
    assert len(result_large['returns']) == 1000
    assert result_large['pv_0'] > result_small['pv_0']
    print("test_mc_shapes_and_monotonicity passed")


def test_weights_sum():
    """test that weights sum to approximately 1"""
    prices = {'AAPL': 150.0, 'MSFT': 300.0, 'GOOGL': 2800.0}
    shares = {'AAPL': 10, 'MSFT': 5, 'GOOGL': 1}
    
    weights = compute_weights_from_shares(prices, shares)
    total_weight = sum(weights.values())
    
    assert abs(total_weight - 1.0) < 1e-10
    
    # test zero shares
    shares_zero = {'AAPL': 0, 'MSFT': 0, 'GOOGL': 0}
    weights_zero = compute_weights_from_shares(prices, shares_zero)
    assert all(w == 0 for w in weights_zero.values())
    
    print("test_weights_sum passed")


def test_liquidity_score_range():
    """test that liquidity scores are in valid range"""
    liq_metrics = {
        'adv_63d': 1e8,
        'adv_252d': 1.5e8,
        'trend_slope': 0.001,
        'amihud_proxy': 0.0001,
        'has_data': True
    }
    
    score = project_liquidity_score(liq_metrics, 5.0)
    assert 0 <= score <= 100
    
    # test no data case
    no_data_metrics = {'has_data': False}
    score_no_data = project_liquidity_score(no_data_metrics, 5.0)
    assert score_no_data == 0.0
    
    print("test_liquidity_score_range passed")


def test_verdict_logic():
    """test that verdict logic flips correctly with thresholds"""
    good_metrics = {
        'expected_cagr': 0.10,
        'prob_negative': 0.15,
        'liquidity_score': 60.0
    }
    
    verdict, reasons = generate_verdict(good_metrics, 0.07, 0.25, 40.0)
    assert verdict == "YES"
    
    bad_cagr = {
        'expected_cagr': 0.05,
        'prob_negative': 0.15,
        'liquidity_score': 60.0
    }
    verdict, reasons = generate_verdict(bad_cagr, 0.07, 0.25, 40.0)
    assert verdict == "NO"
    assert any("cagr" in r.lower() for r in reasons)
    
    print("test_verdict_logic passed")


if __name__ == "__main__":
    # run tests
    print("running portfolio projection tests...")
    test_mc_shapes_and_monotonicity()
    test_weights_sum()
    test_liquidity_score_range()
    test_verdict_logic()
    print("\nAll tests passed!")

