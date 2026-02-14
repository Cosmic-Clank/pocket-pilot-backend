import asyncio
import datetime
import json
import statistics
import smtplib
import os
from email.message import EmailMessage
from typing import List, Optional, Union, Tuple, Dict, Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from openai import OpenAI
import yfinance as yf

load_dotenv()

# Load email credentials from .env
EMAIL_SENDER = "pocketpilot8@gmail.com"
EMAIL_PASSWORD = os.getenv("GOOGLE_APP_PASSWORD")

# -------------------- App Setup --------------------

app = FastAPI(title="Pocket Pilot API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI()
UAE_TZ = datetime.timezone(datetime.timedelta(hours=4))

# FX rate cache: currency -> rate (AED)
FX_RATE_CACHE: Dict[str, float] = {}

# -------------------- OTP Models --------------------


class SendOTPRequest(BaseModel):
    otp: str = Field(..., min_length=6, max_length=6, pattern="^[0-9]{6}$")
    email: str


class SendOTPResponse(BaseModel):
    success: bool
    message: str


# -------------------- Receipt Models --------------------


class ProcessReceiptRequest(BaseModel):
    receipt_base64: str


class ProcessReceiptResponse(BaseModel):
    title: str
    amount: float
    category: str
    type: str
    transaction_date: str
    notes: str | None
    receipt_url: str | None
    vendor: str | None
    ocr_confidence: float | None


# -------------------- Top Picks Models --------------------


class Transaction(BaseModel):
    id: Optional[Union[str, int]] = None
    title: Optional[str] = None
    amount: float
    category: Optional[str] = None
    type: str = Field(..., pattern="^(income|expense)$",
                      description="income or expense")
    transaction_date: Optional[str] = None


class Budget(BaseModel):
    id: Optional[Union[str, int]] = None
    category: Optional[str] = None
    amount: float


class EmergencyFund(BaseModel):
    autoInvest: float = 0


class TopPicksRequest(BaseModel):
    monthly_balance_after_budget: float
    # If None, uses default candidate universe
    stocks: Optional[List[str]] = None


class TopPickItem(BaseModel):
    id: str
    symbol: str
    company: str
    price: str
    changePct: str
    changeColor: str
    badge: str
    badgeColor: str

    # Keeping aiScore for frontend compatibility, but it's a simple heuristic score (not real AI).
    aiScore: str
    scoreName: str

    thirtyDay: str
    sevenDay: str
    volatility30d: str

    why: str
    suggestedInvestment: str
    sharesToBuy: str


class TopPicksResponse(BaseModel):
    picks: List[TopPickItem]


class BatchPricesRequest(BaseModel):
    symbols: List[str]


class StockPriceData(BaseModel):
    price: float
    change: float
    changePercent: float


class SavingsTipRequest(BaseModel):
    transactions: List[Transaction] = Field(default_factory=list)
    budgets: List[Budget] = Field(default_factory=list)
    savings_goal: float = 5000.0


class SavingsTipResponse(BaseModel):
    title: str
    suggestion: str
    rationale: str
    estimated_monthly_savings: Optional[float] = None
    action_items: List[str] = Field(default_factory=list)


class InvestIdeaResponse(BaseModel):
    symbol: str
    company: str
    price: float
    changePct: float
    thesis: str
    badge: str
    badgeColor: str

# -------------------- Health + Root --------------------


@app.get("/health")
async def health_check():
    return {"status": "ok", "message": "Pocket Pilot API is running"}


@app.get("/")
async def root():
    return {
        "message": "Welcome to Pocket Pilot API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "send_otp": "/api/sendotp",
            "process_receipt": "/api/process-receipt",
            "top_picks": "/api/top-picks",
            "batch_prices": "/api/stock/batch-prices",
            "ai_save_money": "/api/ai/save-money",
            "ai_invest_idea": "/api/ai/invest-idea",
        },
    }


# -------------------- OTP Endpoint --------------------


@app.post("/api/sendotp", response_model=SendOTPResponse)
async def send_otp(request: SendOTPRequest):
    """
    Send a 6-digit OTP code to the provided email address via Gmail SMTP.
    """
    try:
        if not EMAIL_PASSWORD:
            raise HTTPException(
                status_code=500,
                detail="Email configuration is missing. Please set EMAIL_PASSWORD in .env"
            )

        # Create email message
        msg = EmailMessage()
        msg["Subject"] = "Your Pocket Pilot Login Code"
        msg["From"] = EMAIL_SENDER
        msg["To"] = request.email

        # Plain text fallback
        plain_text = f"""Hello,

Your Pocket Pilot login verification code is:

{request.otp}

This code will expire in 10 minutes.

If you didn't request this code, please ignore this email.

Best regards,
Pocket Pilot Team
"""
        msg.set_content(plain_text)

        # Beautiful HTML email body
        html_body = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Your Pocket Pilot Login Code</title>
</head>
<body style="margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif; background-color: #F3F4F6;">
    <table role="presentation" style="width: 100%; border-collapse: collapse;">
        <tr>
            <td style="padding: 40px 20px;">
                <table role="presentation" style="max-width: 600px; margin: 0 auto; background-color: #FFFFFF; border-radius: 16px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1); overflow: hidden;">
                    <!-- Header -->
                    <tr>
                        <td style="background: linear-gradient(135deg, #155DFC 0%, #0D47C7 100%); padding: 40px 40px 30px; text-align: center;">
                            <h1 style="margin: 0; color: #FFFFFF; font-size: 28px; font-weight: 700; letter-spacing: -0.5px;">
                                🛡️ Pocket Pilot
                            </h1>
                            <p style="margin: 8px 0 0; color: #E0EAFF; font-size: 14px; font-weight: 500;">
                                Your Financial Co-Pilot
                            </p>
                        </td>
                    </tr>
                    
                    <!-- Content -->
                    <tr>
                        <td style="padding: 40px;">
                            <h2 style="margin: 0 0 16px; color: #111827; font-size: 24px; font-weight: 600;">
                                Verify Your Login
                            </h2>
                            <p style="margin: 0 0 32px; color: #6B7280; font-size: 16px; line-height: 1.6;">
                                Enter this verification code to complete your sign-in:
                            </p>
                            
                            <!-- OTP Box -->
                            <div style="background: linear-gradient(135deg, #EFF5FF 0%, #E0EAFF 100%); border: 2px solid #155DFC; border-radius: 12px; padding: 24px; text-align: center; margin: 0 0 32px;">
                                <div style="font-size: 42px; font-weight: 700; letter-spacing: 8px; color: #155DFC; font-family: 'Courier New', monospace;">
                                    {request.otp}
                                </div>
                            </div>
                            
                            <!-- Info Box -->
                            <div style="background-color: #FEF3C7; border-left: 4px solid #F59E0B; padding: 16px 20px; border-radius: 8px; margin: 0 0 32px;">
                                <p style="margin: 0; color: #92400E; font-size: 14px; line-height: 1.5;">
                                    ⏱️ <strong>Expires in 10 minutes</strong><br>
                                    For your security, this code will expire soon.
                                </p>
                            </div>
                            
                            <p style="margin: 0 0 16px; color: #6B7280; font-size: 14px; line-height: 1.6;">
                                If you didn't request this code, you can safely ignore this email. Your account remains secure.
                            </p>
                            
                            <p style="margin: 0; color: #6B7280; font-size: 14px; line-height: 1.6;">
                                Questions? We're here to help at 
                                <a href="mailto:pocketpilot8@gmail.com" style="color: #155DFC; text-decoration: none; font-weight: 500;">pocketpilot8@gmail.com</a>
                            </p>
                        </td>
                    </tr>
                    
                    <!-- Footer -->
                    <tr>
                        <td style="background-color: #F9FAFB; padding: 30px 40px; text-align: center; border-top: 1px solid #E5E7EB;">
                            <p style="margin: 0 0 8px; color: #111827; font-size: 14px; font-weight: 600;">
                                Pocket Pilot
                            </p>
                            <p style="margin: 0; color: #9CA3AF; font-size: 12px; line-height: 1.5;">
                                Your trusted financial companion<br>
                                © 2026 Pocket Pilot. All rights reserved.
                            </p>
                        </td>
                    </tr>
                </table>
                
                <!-- Bottom spacing -->
                <table role="presentation" style="max-width: 600px; margin: 20px auto 0;">
                    <tr>
                        <td style="text-align: center; padding: 0 20px;">
                            <p style="margin: 0; color: #9CA3AF; font-size: 12px; line-height: 1.5;">
                                This is an automated message, please do not reply to this email.
                            </p>
                        </td>
                    </tr>
                </table>
            </td>
        </tr>
    </table>
</body>
</html>"""
        msg.add_alternative(html_body, subtype='html')

        # Send email via Gmail SMTP
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(EMAIL_SENDER, EMAIL_PASSWORD)
            smtp.send_message(msg)

        return SendOTPResponse(
            success=True,
            message=f"OTP sent successfully to {request.email}"
        )

    except smtplib.SMTPException as e:
        print(f"SMTP error sending OTP: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to send email: {str(e)}"
        )
    except Exception as e:
        print(f"Error sending OTP: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error sending OTP: {str(e)}"
        )


# -------------------- Receipt Endpoint --------------------


@app.post("/api/process-receipt", response_model=ProcessReceiptResponse)
async def process_receipt(request: ProcessReceiptRequest):
    try:
        if not request.receipt_base64:
            raise HTTPException(
                status_code=400, detail="receipt_base64 is required")

        today_date = datetime.datetime.now(UAE_TZ).isoformat()

        response = client.responses.parse(
            model="gpt-4.1-mini",
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": f"""Todays date is {today_date}.
Extract the following fields from the receipt image:
- title (Like Grocery shopping, Car Petrol, Hangout with friends, etc.)
- amount
- category (choose from: transport, entertainment, groceries, food, shopping, bills, health, education, other)
- type (expense/income)
- transaction_date (ISO 8601 with time format. If no date is found, use todays date, do not leave it empty)
- notes (dont leave it empty)
- receipt_url (always null)
- vendor
- ocr_confidence (0-1 confidence score)

Return the data in JSON format.""",
                        },
                        {
                            "type": "input_image",
                            "image_url": f"data:image/jpeg;base64,{request.receipt_base64}",
                        },
                    ],
                }  # type: ignore
            ],
            text_format=ProcessReceiptResponse,
        )

        return response.output_parsed

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500, detail="Failed to parse receipt data")
    except Exception as e:
        print(f"Error processing receipt: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Error processing receipt: {str(e)}")


# -------------------- Top Picks Helpers --------------------


def _format_currency(value: float) -> str:
    return f"AED {value:,.2f}" if value >= 100 else f"AED {value:,.0f}"


def _safe_pct_change(new: float, old: float) -> float:
    if old == 0:
        return 0.0
    return (new - old) / old * 100.0


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def _compute_badge(score_0_100: float) -> Tuple[str, str]:
    # Simple rubric that reads well in an app UI
    if score_0_100 >= 75:
        return ("Strong", "#10B981")
    if score_0_100 >= 60:
        return ("Positive", "#155DFC")
    if score_0_100 >= 45:
        return ("Neutral", "#F59E0B")
    return ("Cautious", "#9CA3AF")


def _parse_iso_date(dt_str: Optional[str]) -> Optional[datetime.datetime]:
    if not dt_str:
        return None
    try:
        return datetime.datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
    except Exception:
        return None


def _compute_investable_amount(monthly_balance_after_budget: float) -> Tuple[float, str]:
    """
    Returns (investable_amount, source_label)
    Source label is used to keep the 'why' explanation honest and concise.
    """
    if monthly_balance_after_budget > 0:
        return (monthly_balance_after_budget, "leftover after budgets")

    return (250.0, "demo default")


def _fetch_market_history(ticker: str):
    """Fetch market history for a ticker."""
    tk = yf.Ticker(ticker)
    hist = tk.history(period="90d", interval="1d")
    if hist.empty or len(hist) < 20:
        raise ValueError(f"Insufficient data for {ticker}")
    closes = hist["Close"].dropna().tolist()
    if len(closes) < 20:
        raise ValueError(f"Insufficient close data for {ticker}")

    return tk, closes


def _get_ticker_currency(tk: yf.Ticker, ticker: str) -> Optional[str]:
    try:
        fast_info = getattr(tk, "fast_info", None) or {}
        currency = fast_info.get("currency")
        if currency:
            return currency
    except Exception:
        pass

    try:
        info = tk.info or {}
        return info.get("currency")
    except Exception:
        return None


def _fetch_fx_rate_to_aed(currency: Optional[str]) -> float:
    """Fetch FX rate with caching to avoid repeated API calls."""
    if not currency:
        return 1.0

    currency = currency.upper()
    if currency == "AED":
        return 1.0

    # Check cache first
    if currency in FX_RATE_CACHE:
        return FX_RATE_CACHE[currency]

    pair = f"{currency}AED=X"
    try:
        fx = yf.Ticker(pair)
        hist = fx.history(period="5d", interval="1d")
        if hist.empty:
            raise ValueError(f"No FX data for {pair}")
        rate = float(hist["Close"].dropna().iloc[-1])
        FX_RATE_CACHE[currency] = rate  # Cache it
        return rate
    except Exception as e:
        print(f"FX rate lookup failed for {currency}->AED: {e}")
        FX_RATE_CACHE[currency] = 1.0  # Cache default for this session
        return 1.0


def _compute_market_signals(closes: List[float]) -> Dict[str, Any]:
    """
    Student-project signal:
    - 7d and 30d momentum (%)
    - 1d change (%)
    - 30d volatility (std dev of daily returns, %)
    """
    price = closes[-1]
    prev_close = closes[-2]

    seven_ref = closes[-8] if len(closes) >= 8 else closes[0]
    thirty_ref = closes[-31] if len(closes) >= 31 else closes[0]

    day_change_pct = _safe_pct_change(price, prev_close)
    seven_day_pct = _safe_pct_change(price, seven_ref)
    thirty_day_pct = _safe_pct_change(price, thirty_ref)

    recent = closes[-31:] if len(closes) >= 31 else closes
    returns = []
    for i in range(1, len(recent)):
        old = recent[i - 1]
        new = recent[i]
        if old != 0:
            returns.append((new / old) - 1.0)

    vol_pct = (statistics.pstdev(returns) * 100.0) if len(returns) > 1 else 0.0

    # Explainable ranking heuristic (not a real investing model)
    raw_signal = (0.6 * thirty_day_pct) + \
        (0.4 * seven_day_pct) - (0.3 * vol_pct)

    return {
        "price": price,
        "day_change_pct": day_change_pct,
        "seven_day_pct": seven_day_pct,
        "thirty_day_pct": thirty_day_pct,
        "volatility_30d_pct": vol_pct,
        "raw_signal": raw_signal,
    }


def _get_company_name(tk: yf.Ticker, ticker: str) -> str:
    # Keep robust; yfinance can be inconsistent.
    try:
        info = tk.info or {}
        return info.get("shortName") or info.get("longName") or ticker
    except Exception:
        return ticker


def _normalize_scores(raw_values: List[float]) -> List[float]:
    """
    Maps raw signals to 0..100 across the candidate set.
    """
    if not raw_values:
        return []
    lo = min(raw_values)
    hi = max(raw_values)
    if hi == lo:
        return [50.0 for _ in raw_values]
    return [((v - lo) / (hi - lo)) * 100.0 for v in raw_values]


def _build_why_message(
    *,
    investable_total: float,
    investable_source: str,
    allocation_amount: float,
    market: Dict[str, Any],
    score_0_100: float,
) -> str:
    """
    App-friendly, professional, concise reasoning (shown in UI).
    """
    # 1) Money-fit line (personalized)
    if investable_source == "leftover after budgets":
        money_line = (
            f"Budget fit: allocating {_format_currency(allocation_amount)} from your monthly leftover "
            f"({_format_currency(investable_total)} after budgets)."
        )
    else:
        money_line = f"Budget fit: allocating {_format_currency(allocation_amount)} (demo allocation)."

    # 2) Signal line (market-based, simple)
    signal_line = (
        f"Signal: 30d {market['thirty_day_pct']:+.1f}%, 7d {market['seven_day_pct']:+.1f}%, "
        f"volatility {market['volatility_30d_pct']:.1f}% → score {score_0_100:.0f}/100."
    )

    # 3) Short disclaimer (mentor-safe)
    disclaimer = "Educational ranking for Pocket Pilot (not financial advice)."

    return " ".join([money_line, signal_line, disclaimer])


def _build_pick_item(
    *,
    ticker: str,
    company: str,
    market: Dict[str, Any],
    score_0_100: float,
    allocation_amount: float,
    investable_total: float,
    investable_source: str,
) -> TopPickItem:
    badge, badge_color = _compute_badge(score_0_100)

    fx_rate = float(market.get("fx_rate_to_aed") or 1.0)
    price_aed = market["price"] * fx_rate
    shares = 0.0 if price_aed <= 0 else max(0.0, allocation_amount / price_aed)

    change_color = "#10B981" if market["day_change_pct"] >= 0 else "#EF4444"

    why = _build_why_message(
        investable_total=investable_total,
        investable_source=investable_source,
        allocation_amount=allocation_amount,
        market=market,
        score_0_100=score_0_100,
    )

    return TopPickItem(
        id=ticker.lower(),
        symbol=ticker,
        company=company,
        price=_format_currency(price_aed),
        changePct=f"{market['day_change_pct']:+.2f}%",
        changeColor=change_color,
        badge=badge,
        badgeColor=badge_color,
        aiScore=f"{score_0_100:.0f}/100",
        scoreName="Momentum signal score",
        thirtyDay=f"{market['thirty_day_pct']:+.1f}%",
        sevenDay=f"{market['seven_day_pct']:+.1f}%",
        volatility30d=f"{market['volatility_30d_pct']:.1f}%",
        why=why,
        suggestedInvestment=_format_currency(allocation_amount),
        sharesToBuy=f"{shares:.2f} shares" if shares >= 0.01 else "<0.01 shares",
    )


# -------------------- AI Notification Helpers --------------------


def _prepare_recent_transactions(transactions: List[Transaction], limit: int = 8) -> List[Dict[str, Union[str, float]]]:
    """Keep only the most recent transactions with light structure."""
    enriched = []
    for tx in transactions:
        dt = _parse_iso_date(tx.transaction_date)
        iso_ts = dt.isoformat() if dt else (tx.transaction_date or "")
        enriched.append({
            "title": tx.title or "transaction",
            "amount": float(tx.amount),
            "category": tx.category or "other",
            "type": tx.type,
            "transaction_date": iso_ts,
        })

    enriched.sort(key=lambda item: item.get(
        "transaction_date") or "", reverse=True)
    return enriched[:limit]


def _prepare_budget_goals(budgets: List[Budget]) -> List[Dict[str, Union[str, float]]]:
    return [{
        "category": b.category or "other",
        "amount": float(b.amount)
    } for b in budgets]


def _build_savings_prompt(*, recent_tx: List[Dict[str, Union[str, float]]], budgets: List[Dict[str, Union[str, float]]], savings_goal: float) -> str:
    return (
        "You are a concise financial coach for a consumer budgeting app. "
        "Generate one actionable, specific money-saving suggestion based on the user's recent transactions and budgets. "
        "Respond ONLY with JSON that matches the provided schema. "
        "Keep tone encouraging and practical."
        f"\nSavings goal (monthly): {savings_goal:.2f}"
        f"\nRecent transactions (JSON): {json.dumps(recent_tx)}"
        f"\nBudget goals (JSON): {json.dumps(budgets)}"
        "\nSchema: {\"title\": string, \"suggestion\": string, \"rationale\": string, \"estimated_monthly_savings\": number, \"action_items\": array of short strings}"
        "\nRules:"
        "\n- Focus on one impactful action the user can take this month."
        "\n- Be concrete with numbers if possible."
        "\n- If data is sparse, give a general but specific tip (e.g., set an AED amount cap for a category)."
        "\n- Keep action_items to 2-3 bullet-ready strings."
        "\n- The currency of money should be in AED"
    )


def _get_default_candidate_universe() -> List[str]:
    """
    Curated list of 20 high-quality, liquid stocks across major sectors.
    Optimized for performance (reduced from 110 for faster parallel processing).
    """
    return [
        # Tech giants (largest, most liquid)
        "AAPL", "MSFT", "NVDA", "GOOGL", "META",
        # Growth/Cloud
        "TSLA", "NFLX", "CRM", "ADBE",
        # Finance
        "JPM", "V", "MA",
        # Healthcare
        "JNJ", "UNH", "PFE",
        # Retail/Consumer
        "AMZN", "WMT", "MCD",
        # Energy/Industrials
        "XOM", "BA", "CAT"
    ]


async def _fetch_ticker_data(ticker: str, semaphore: asyncio.Semaphore) -> Optional[Dict[str, Any]]:
    """Fetch market data for a single ticker with concurrency control."""
    async with semaphore:
        try:
            tk, closes = _fetch_market_history(ticker)
            market = _compute_market_signals(closes)
            company = _get_company_name(tk, ticker)
            currency = _get_ticker_currency(tk, ticker)
            fx_rate = _fetch_fx_rate_to_aed(currency)
            market["currency"] = currency or ""
            market["fx_rate_to_aed"] = fx_rate

            return {
                "ticker": ticker,
                "company": company,
                "market": market,
                "raw_signal": market["raw_signal"],
            }
        except Exception as e:
            print(f"Skipping {ticker}: {e}")
            return None


async def _pick_top_stock_idea(stocks: Optional[List[str]] = None) -> InvestIdeaResponse:
    """Return a single momentum-based stock idea (with async concurrent fetching)."""
    candidate_universe = stocks or _get_default_candidate_universe()

    # Fetch all tickers concurrently
    semaphore = asyncio.Semaphore(5)
    tasks = [
        _fetch_ticker_data(ticker, semaphore)
        for ticker in candidate_universe
    ]
    results = await asyncio.gather(*tasks)
    rows = [r for r in results if r is not None]

    if not rows:
        raise HTTPException(
            status_code=502, detail="Unable to fetch market data right now")

    raw_values = [r["raw_signal"] for r in rows]
    norm_scores = _normalize_scores(raw_values)
    for r, s in zip(rows, norm_scores):
        r["score_0_100"] = _clamp(float(s), 0.0, 100.0)

    rows.sort(key=lambda r: r["score_0_100"], reverse=True)
    winner = rows[0]

    badge, badge_color = _compute_badge(winner["score_0_100"])
    market = winner["market"]
    fx_rate = float(market.get("fx_rate_to_aed") or 1.0)
    price_aed = market["price"] * fx_rate

    thesis = (
        f"Momentum snapshot: 30d {market['thirty_day_pct']:+.1f}%, "
        f"7d {market['seven_day_pct']:+.1f}%, volatility {market['volatility_30d_pct']:.1f}%. "
        "Educational only — not financial advice."
    )

    return InvestIdeaResponse(
        symbol=winner["ticker"],
        company=winner["company"],
        price=round(price_aed, 2),
        changePct=round(market["day_change_pct"], 2),
        thesis=thesis,
        badge=badge,
        badgeColor=badge_color,
    )


# -------------------- Top Picks Endpoint --------------------


@app.post("/api/top-picks", response_model=TopPicksResponse)
async def top_picks(request: TopPicksRequest):
    try:
        print("Generating top picks for request:", request)
        # 1) Use monthly balance after budgets sent from the app
        investable_total, investable_source = _compute_investable_amount(
            float(request.monthly_balance_after_budget))

        # 2) Use provided stocks or fall back to default candidate universe
        candidate_universe = request.stocks or _get_default_candidate_universe()

        # 3) Fetch market signals concurrently (5 at a time to avoid rate limiting)
        semaphore = asyncio.Semaphore(5)
        tasks = [
            _fetch_ticker_data(ticker, semaphore)
            for ticker in candidate_universe
        ]
        results = await asyncio.gather(*tasks)
        rows = [r for r in results if r is not None]

        if not rows:
            raise HTTPException(
                status_code=502, detail="Unable to fetch market data right now")

        # 4) Normalize signals to 0..100 for clean scoring
        raw_values = [r["raw_signal"] for r in rows]
        norm_scores = _normalize_scores(raw_values)
        for r, s in zip(rows, norm_scores):
            r["score_0_100"] = _clamp(float(s), 0.0, 100.0)

        # 5) Pick top 5
        rows.sort(key=lambda r: r["score_0_100"], reverse=True)
        top = rows[:5]

        # 6) Allocate investable across picks (mentor-friendly + logical)
        weights = [0.30, 0.25, 0.20, 0.15, 0.10]
        allocations = [investable_total * w for w in weights[: len(top)]]

        picks = []
        for r, alloc in zip(top, allocations):
            picks.append(
                _build_pick_item(
                    ticker=r["ticker"],
                    company=r["company"],
                    market=r["market"],
                    score_0_100=r["score_0_100"],
                    allocation_amount=alloc,
                    investable_total=investable_total,
                    investable_source=investable_source,
                )
            )

        return TopPicksResponse(picks=picks)

    except HTTPException:
        raise
    except Exception as e:
        print(f"Top picks error: {e}")
        raise HTTPException(
            status_code=500, detail="Failed to generate top picks")


# -------------------- AI Notification Endpoints --------------------


@app.post("/api/ai/save-money", response_model=SavingsTipResponse)
async def ai_save_money(request: SavingsTipRequest):
    try:
        recent_tx = _prepare_recent_transactions(request.transactions)
        budgets = _prepare_budget_goals(request.budgets)

        prompt = _build_savings_prompt(
            recent_tx=recent_tx,
            budgets=budgets,
            savings_goal=float(request.savings_goal or 5000.0),
        )

        completion = client.beta.chat.completions.parse(
            model="gpt-4.1-mini",
            messages=[{"role": "user", "content": prompt}],
            response_format=SavingsTipResponse,
        )

        return completion.choices[0].message.parsed

    except HTTPException:
        raise
    except Exception as e:
        print(f"AI save-money error: {e}")
        raise HTTPException(
            status_code=500, detail="Failed to generate savings tip")


@app.get("/api/ai/invest-idea", response_model=InvestIdeaResponse)
async def ai_invest_idea(stocks: Optional[str] = None):
    """
    Get top stock idea.
    Query param 'stocks' (comma-separated) to override default universe.
    Example: /api/ai/invest-idea?stocks=AAPL,GOOGL,TSLA
    """
    try:
        stock_list = None
        if stocks:
            stock_list = [s.strip().upper()
                          for s in stocks.split(",") if s.strip()]
        return await _pick_top_stock_idea(stocks=stock_list)
    except HTTPException:
        raise
    except Exception as e:
        print(f"AI invest idea error: {e}")
        raise HTTPException(
            status_code=500, detail="Failed to generate invest idea")


# -------------------- Batch Prices Endpoint --------------------


@app.post("/api/stock/batch-prices")
async def batch_prices(request: BatchPricesRequest):
    """
    Fetch current price and daily change for multiple stock symbols.
    Returns a dict mapping symbol -> {price, change, changePercent}
    All prices are converted to AED.
    """
    try:
        result = {}

        for symbol in request.symbols:
            try:
                tk, closes = _fetch_market_history(symbol)
                if len(closes) < 2:
                    print(f"Warning: {symbol} has insufficient close data")
                    continue

                current_price = closes[-1]
                prev_price = closes[-2]
                change = current_price - prev_price
                change_pct = (change / prev_price *
                              100) if prev_price != 0 else 0.0

                # Convert to AED using FX rate
                currency = _get_ticker_currency(tk, symbol)
                fx_rate = _fetch_fx_rate_to_aed(currency)
                price_aed = current_price * fx_rate
                change_aed = change * fx_rate

                print(
                    f"Batch price {symbol}: {current_price} {currency or 'USD'} -> {price_aed} AED (fx: {fx_rate})")

                result[symbol] = StockPriceData(
                    price=round(price_aed, 2),
                    change=round(change_aed, 2),
                    changePercent=round(change_pct, 2),
                ).model_dump()

            except Exception as e:
                print(f"Error fetching {symbol}: {e}")
                result[symbol] = StockPriceData(
                    price=0.0,
                    change=0.0,
                    changePercent=0.0,
                ).model_dump()
                continue

        return result

    except Exception as e:
        print(f"Batch prices error: {e}")
        raise HTTPException(
            status_code=500, detail="Failed to fetch batch prices")


# -------------------- Run Local --------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
