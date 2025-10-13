"""
quick test to verify yahoo finance connection works
"""
import yfinance as yf

print("testing yahoo finance connection...")

try:
    # try to fetch AAPL data
    ticker = yf.Ticker("AAPL")
    hist = ticker.history(period="5d")
    
    if not hist.empty:
        print("✅ connection works!")
        print(f"\naapl last 5 days:")
        print(hist[['Close', 'Volume']].tail())
        print(f"\ncurrent price: ${hist['Close'].iloc[-1]:.2f}")
    else:
        print("❌ connection failed - no data returned")
        
except Exception as e:
    print(f"❌ error: {e}")
    print("\npossible issues:")
    print("- no internet connection")
    print("- yahoo finance is down")
    print("- firewall blocking access")

