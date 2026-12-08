from __future__ import annotations

from typing import Dict, Optional
import requests

COMPANY_TO_TICKER_MAP: Dict[str, str] = {
    "TCS": "TCS.NS",
    "INFOSYS": "INFY.NS",
    "WIPRO": "WIPRO.NS",
    "HDFC BANK": "HDFCBANK.NS",
    "RELIANCE": "RELIANCE.NS",
    "ICICI BANK": "ICICIBANK.NS",
    "BHARTI AIRTEL": "BHARTIARTL.NS",
    "LARSEN & TOUBRO": "LT.NS",
    "AXIS BANK": "AXISBANK.NS",
    "KOTAK MAHINDRA BANK": "KOTAKBANK.NS",
    "ULTRATECH CEMENT": "ULTRACEMCO.NS",
    "HCL TECHNOLOGIES": "HCLTECH.NS",
    "MARUTI SUZUKI": "MARUTI.NS",
    "TATA MOTORS": "TATAMOTORS.NS",
    "TATA STEEL": "TATASTEEL.NS",
    "MAHINDRA & MAHINDRA": "M&M.NS",
    "ASIAN PAINTS": "ASIANPAINT.NS",
    "SUN PHARMACEUTICAL": "SUNPHARMA.NS",
    "STATE BANK OF INDIA": "SBIN.NS",
    "BAJAJ FINANCE": "BAJFINANCE.NS",
    "APPLE": "AAPL",
    "MICROSOFT": "MSFT",
    "AMAZON": "AMZN",
    "GOOGLE": "GOOG",
    "ALPHABET": "GOOGL",
    "META": "META",
    "TESLA": "TSLA",
    "NVIDIA": "NVDA",
    "JPMORGAN CHASE": "JPM",
    "VISA": "V",
    "WALMART": "WMT",
    "NETFLIX": "NFLX",
}

CURRENCY_SYMBOLS: Dict[str, str] = {
    "INR": "₹",
    "USD": "$",
    "EUR": "€",
    "GBP": "£",
    "JPY": "¥",
    "CNY": "¥",
    "CAD": "C$",
    "AUD": "A$",
    "CHF": "Fr.",
    "SGD": "S$",
    "HKD": "HK$",
}


def get_currency_symbol(currency_code: str) -> str:
    return CURRENCY_SYMBOLS.get(currency_code.upper(), f"{currency_code} ")


def resolve_company_to_ticker(query: str) -> Optional[str]:
    """Resolve a company name or raw ticker symbol to a valid Yahoo Finance ticker."""
    if not query or not isinstance(query, str):
        return None

    normalized = query.strip().upper()
    if normalized in COMPANY_TO_TICKER_MAP:
        return COMPANY_TO_TICKER_MAP[normalized]

    # If user already passed an exchange-qualified ticker like TCS.NS or AAPL
    if "." in normalized and " " not in normalized:
        return normalized

    try:
        url = f"https://query2.finance.yahoo.com/v1/finance/search?q={normalized}"
        headers = {"User-Agent": "Mozilla/5.0 (compatible; MTechSMP/2.0)"}
        response = requests.get(url, headers=headers, timeout=6)
        response.raise_for_status()
        quotes = response.json().get("quotes", [])
        if quotes:
            return quotes[0].get("symbol")
    except Exception:
        pass

    # Fallback: if single token without spaces, treat as ticker
    if " " not in normalized and 1 <= len(normalized) <= 12:
        return normalized
    return None


def get_market_benchmark_tickers(ticker: str) -> tuple[str, str]:
    """Return (market_index_ticker, volatility_index_ticker) for regional context."""
    upper = ticker.upper()
    if upper.endswith(".NS") or upper.endswith(".BO"):
        return "^NSEI", "^INDIAVIX"
    return "^GSPC", "^VIX"
