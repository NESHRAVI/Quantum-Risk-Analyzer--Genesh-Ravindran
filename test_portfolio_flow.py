"""
test the complete portfolio projection flow
"""
from portfolio_projections import (
    get_price_history, get_latest_price,
    compute_returns_and_params, build_corr_matrix,
    simulate_portfolio_end, compute_liquidity_metrics,
    project_liquidity_score, compute_portfolio_liquidity_score,
    compute_weights_from_shares, generate_verdict
)

print("=" * 60)
print("testing portfolio projection pipeline")
print("=" * 60)

# test with AAPL
ticker = "AAPL"
shares = 10

print(f"\n1. fetching data for {ticker}...")
df_hist = get_price_history(ticker, period="5y")

if df_hist.empty:
    print(f"❌ failed to fetch data for {ticker}")
    exit(1)

print(f"✅ got {len(df_hist)} days of data")

print(f"\n2. computing parameters...")
returns, mu, sigma = compute_returns_and_params(df_hist)
print(f"✅ μ (annual): {mu:.2%}")
print(f"✅ σ (annual): {sigma:.2%}")
print(f"✅ returns series: {len(returns)} points")

print(f"\n3. getting current price...")
price = get_latest_price(ticker)
print(f"✅ current price: ${price:.2f}")

print(f"\n4. computing liquidity metrics...")
liq_metrics = compute_liquidity_metrics(df_hist)
print(f"✅ adv (252d): ${liq_metrics['adv_252d']:,.0f}")
print(f"✅ trend slope: {liq_metrics['trend_slope']:.6f}")
print(f"✅ amihud proxy: {liq_metrics['amihud_proxy']:.6f}")

print(f"\n5. projecting liquidity score...")
liq_score = project_liquidity_score(liq_metrics, 5.0)
print(f"✅ liquidity score: {liq_score:.1f}/100")

print(f"\n6. running monte carlo simulation (1000 sims)...")
prices_dict = {ticker: price}
mu_dict = {ticker: mu}
sigma_dict = {ticker: sigma}
shares_dict = {ticker: shares}
corr_matrix = [[1.0]]

sim_results = simulate_portfolio_end(
    prices_dict, mu_dict, sigma_dict, corr_matrix, 
    shares_dict, 5.0, 1000
)

print(f"✅ expected cagr: {sim_results['expected_cagr']:.2%}")
print(f"✅ median cagr: {sim_results['median_cagr']:.2%}")
print(f"✅ downside prob: {sim_results['prob_negative']:.1%}")
print(f"✅ var (5%): {sim_results['var_5pct']:.1%}")
print(f"✅ projected vol: {sim_results['projected_vol']:.1%}")

print(f"\n7. generating verdict...")
verdict_metrics = {
    'expected_cagr': sim_results['expected_cagr'],
    'prob_negative': sim_results['prob_negative'],
    'liquidity_score': liq_score
}
verdict, reasons = generate_verdict(verdict_metrics, 0.07, 0.25, 40.0)

print(f"{'✅' if verdict == 'YES' else '❌'} verdict: {verdict}")
print(f"   reasons: {', '.join(reasons)}")

print("\n" + "=" * 60)
print("✅ ALL TESTS PASSED - portfolio projections work!")
print("=" * 60)

print("\nif this works but streamlit doesn't, the issue is in the UI code.")

