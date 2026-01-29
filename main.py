import datetime
import json
import statistics
import time
from typing import List, Optional, Union, Tuple, Dict, Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from openai import OpenAI
import yfinance as yf

load_dotenv()

# -------------------- Cache System --------------------


class StockDataCache:
    """
    Simple in-memory cache with TTL for stock market data.
    Reduces yfinance API calls and improves response times.
    """

    def __init__(self, ttl_seconds: int = 300):
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._ttl = ttl_seconds

    def get(self, key: str) -> Optional[Any]:
        """Get cached data if it exists and hasn't expired."""
        if key not in self._cache:
            return None

        entry = self._cache[key]
        if time.time() - entry["timestamp"] > self._ttl:
            # Expired - remove it
            del self._cache[key]
            return None

        return entry["data"]

    def set(self, key: str, data: Any) -> None:
        """Store data in cache with current timestamp."""
        self._cache[key] = {
            "data": data,
            "timestamp": time.time()
        }

    def clear(self) -> None:
        """Clear all cached data."""
        self._cache.clear()

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics for monitoring."""
        now = time.time()
        valid_entries = sum(1 for entry in self._cache.values()
                            if now - entry["timestamp"] <= self._ttl)

        return {
            "total_entries": len(self._cache),
            "valid_entries": valid_entries,
            "expired_entries": len(self._cache) - valid_entries,
            "ttl_seconds": self._ttl
        }


# Initialize cache with 5-minute TTL (good balance for stock data)
stock_cache = StockDataCache(ttl_seconds=300)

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
    transactions: List[Transaction] = Field(default_factory=list)
    budgets: List[Budget] = Field(default_factory=list)
    emergencyFund: EmergencyFund = Field(default_factory=EmergencyFund)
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
            "process_receipt": "/api/process-receipt",
            "top_picks": "/api/top-picks",
            "batch_prices": "/api/stock/batch-prices",
            "ai_save_money": "/api/ai/save-money",
            "ai_invest_idea": "/api/ai/invest-idea",
            "cache_stats": "/api/cache/stats",
            "cache_clear": "/api/cache/clear",
        },
    }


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
    return f"${value:,.2f}" if value >= 100 else f"${value:,.0f}"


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


def _monthly_money_snapshot(payload: TopPicksRequest, now: datetime.datetime) -> Dict[str, float]:
    """
    Lightweight 'this month' snapshot for app-friendly reasoning.
    If transaction_date is missing/invalid, we treat it as in-month
    (keeps student demos usable).
    """
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

    income = 0.0
    expenses = 0.0

    for t in payload.transactions:
        dt = _parse_iso_date(t.transaction_date)

        in_month = True
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UAE_TZ)
            in_month = month_start <= dt <= now

        if not in_month:
            continue

        if t.type.lower() == "income":
            income += float(t.amount)
        elif t.type.lower() == "expense":
            expenses += float(t.amount)

    budgets = sum(float(b.amount) for b in payload.budgets)

    net_cashflow = income - expenses
    planned_leftover = net_cashflow - budgets

    return {
        "income": income,
        "expenses": expenses,
        "budgets": budgets,
        "net_cashflow": net_cashflow,
        "planned_leftover": planned_leftover,
    }


def _compute_investable_amount(snapshot: Dict[str, float], payload: TopPicksRequest) -> Tuple[float, str]:
    """
    Returns (investable_amount, source_label)
    Source label is used to keep the 'why' explanation honest and concise.
    """
    planned_leftover = snapshot["planned_leftover"]

    if planned_leftover > 0:
        return (planned_leftover, "leftover after budgets")

    fallback = float(payload.emergencyFund.autoInvest or 0)
    if fallback > 0:
        return (fallback, "auto-invest fallback")

    return (250.0, "demo default")


def _fetch_market_history(ticker: str):
    """
    Fetch market history for a ticker with caching.
    Cache key: ticker-90d-1d (ticker-period-interval)
    """
    cache_key = f"{ticker}-90d-1d"

    # Try to get from cache first
    cached_data = stock_cache.get(cache_key)
    if cached_data is not None:
        return cached_data["ticker_obj"], cached_data["closes"]

    # Cache miss - fetch from yfinance
    tk = yf.Ticker(ticker)
    hist = tk.history(period="90d", interval="1d")
    if hist.empty or len(hist) < 20:
        raise ValueError(f"Insufficient data for {ticker}")
    closes = hist["Close"].dropna().tolist()
    if len(closes) < 20:
        raise ValueError(f"Insufficient close data for {ticker}")

    # Store in cache
    stock_cache.set(cache_key, {
        "ticker_obj": tk,
        "closes": closes
    })

    return tk, closes


def _compute_market_signals(closes: List[float]) -> Dict[str, float]:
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
    snapshot: Dict[str, float],
    investable_total: float,
    investable_source: str,
    allocation_amount: float,
    market: Dict[str, float],
    score_0_100: float,
) -> str:
    """
    App-friendly, professional, concise reasoning (shown in UI).
    """
    planned_leftover = snapshot["planned_leftover"]

    # 1) Money-fit line (personalized)
    if investable_source == "leftover after budgets":
        money_line = (
            f"Budget fit: allocating {_format_currency(allocation_amount)} from your monthly leftover "
            f"({_format_currency(planned_leftover)} after budgets)."
        )
    elif investable_source == "auto-invest fallback":
        money_line = (
            f"Budget fit: allocating {_format_currency(allocation_amount)} from your auto-invest amount "
            f"({_format_currency(investable_total)})."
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
    market: Dict[str, float],
    score_0_100: float,
    allocation_amount: float,
    snapshot: Dict[str, float],
    investable_total: float,
    investable_source: str,
) -> TopPickItem:
    badge, badge_color = _compute_badge(score_0_100)

    price = market["price"]
    shares = 0.0 if price <= 0 else max(0.0, allocation_amount / price)

    change_color = "#10B981" if market["day_change_pct"] >= 0 else "#EF4444"

    why = _build_why_message(
        snapshot=snapshot,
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
        price=_format_currency(price),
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
        "\n- If data is sparse, give a general but specific tip (e.g., set a $ amount cap for a category)."
        "\n- Keep action_items to 2-3 bullet-ready strings."
    )


def _get_default_candidate_universe() -> List[str]:
    """
    Hardcoded list of major stocks across all sectors.
    Includes large-cap companies from S&P 500, ETFs, and popular growth stocks.
    """
    return [
        "AAPL", "MSFT", "NVDA", "GOOGL", "META", "TSLA", "AVGO", "AMD", "INTC", "QCOM",
        "CRM", "ADBE", "CSCO", "ORCL", "IBM", "SAP", "INTU", "SNPS", "CDNS", "ASML",
        "NFLX", "UBER", "PYPL", "DASH", "DDOG", "SNOW", "OKTA", "ZM", "CRWD", "NET",
        "JPM", "BAC", "WFC", "GS", "MS", "BLK", "SCHW", "AXP", "V", "MA",
        "BX", "KKR", "APO", "COIN", "CFG", "USB", "TFC", "KEY", "RF", "AMP",
        "JNJ", "UNH", "PFE", "ABBV", "MRK", "LLY", "AZN", "AMGN", "GILD", "BIIB",
        "WMT", "AMZN", "HD", "DIS", "MCD", "SBUX", "NKE", "KO", "PEP", "PG",
        "XOM", "CVX", "MPC", "PSX", "COP", "SLB", "MOS", "CF", "CAT", "DE",
        "BA", "GE", "RTX", "LMT", "NOC", "NEE", "DUK", "SO", "EXC", "AWK",
        "SPY", "QQQ", "IWM", "VTI", "EEM", "VEA", "GLD", "TLT", "AGG", "BND"
    ]


def _pick_top_stock_idea(stocks: Optional[List[str]] = None) -> InvestIdeaResponse:
    """Return a single momentum-based stock idea (cached market data)."""
    candidate_universe = stocks or _get_default_candidate_universe()

    rows = []
    for ticker in candidate_universe:
        try:
            tk, closes = _fetch_market_history(ticker)
            market = _compute_market_signals(closes)
            company = _get_company_name(tk, ticker)

            rows.append(
                {
                    "ticker": ticker,
                    "company": company,
                    "market": market,
                    "raw_signal": market["raw_signal"],
                }
            )
        except Exception as e:
            print(f"Skipping {ticker}: {e}")
            continue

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

    thesis = (
        f"Momentum snapshot: 30d {market['thirty_day_pct']:+.1f}%, "
        f"7d {market['seven_day_pct']:+.1f}%, volatility {market['volatility_30d_pct']:.1f}%. "
        "Educational only — not financial advice."
    )

    return InvestIdeaResponse(
        symbol=winner["ticker"],
        company=winner["company"],
        price=round(market["price"], 2),
        changePct=round(market["day_change_pct"], 2),
        thesis=thesis,
        badge=badge,
        badgeColor=badge_color,
    )


# -------------------- Top Picks Endpoint --------------------


@app.post("/api/top-picks", response_model=TopPicksResponse)
async def top_picks(request: TopPicksRequest):
    try:
        now = datetime.datetime.now(UAE_TZ)

        # 1) User snapshot for personalized (but concise) reasoning
        money_snapshot = _monthly_money_snapshot(request, now)
        investable_total, investable_source = _compute_investable_amount(
            money_snapshot, request)

        # 2) Use provided stocks or fall back to default candidate universe
        candidate_universe = request.stocks or _get_default_candidate_universe()

        # 3) Fetch market signals
        rows = []
        for ticker in candidate_universe:
            try:
                tk, closes = _fetch_market_history(ticker)
                market = _compute_market_signals(closes)
                company = _get_company_name(tk, ticker)

                rows.append(
                    {
                        "ticker": ticker,
                        "company": company,
                        "market": market,
                        "raw_signal": market["raw_signal"],
                    }
                )
            except Exception as e:
                print(f"Skipping {ticker}: {e}")
                continue

        if not rows:
            raise HTTPException(
                status_code=502, detail="Unable to fetch market data right now")

        # 4) Normalize signals to 0..100 for clean scoring
        raw_values = [r["raw_signal"] for r in rows]
        norm_scores = _normalize_scores(raw_values)
        for r, s in zip(rows, norm_scores):
            r["score_0_100"] = _clamp(float(s), 0.0, 100.0)

        # 5) Pick top 3
        rows.sort(key=lambda r: r["score_0_100"], reverse=True)
        top = rows[:3]

        # 6) Allocate investable across picks (mentor-friendly + logical)
        weights = [0.50, 0.30, 0.20]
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
                    snapshot=money_snapshot,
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
        return _pick_top_stock_idea(stocks=stock_list)
    except HTTPException:
        raise
    except Exception as e:
        print(f"AI invest idea error: {e}")
        raise HTTPException(
            status_code=500, detail="Failed to generate invest idea")


# -------------------- Cache Management Endpoints --------------------


@app.get("/api/cache/stats")
async def cache_stats():
    """
    Get cache statistics for monitoring performance.
    Shows total entries, valid entries, and cache hit efficiency.
    """
    return stock_cache.get_stats()


@app.post("/api/cache/clear")
async def cache_clear():
    """
    Clear all cached stock data.
    Useful for forcing fresh data or after market events.
    """
    stock_cache.clear()
    return {"status": "success", "message": "Cache cleared successfully"}


# -------------------- Batch Prices Endpoint --------------------


@app.post("/api/stock/batch-prices")
async def batch_prices(request: BatchPricesRequest):
    """
    Fetch current price and daily change for multiple stock symbols.
    Returns a dict mapping symbol -> {price, change, changePercent}
    """
    try:
        result = {}

        for symbol in request.symbols:
            try:
                tk, closes = _fetch_market_history(symbol)
                if len(closes) < 2:
                    continue

                current_price = closes[-1]
                prev_price = closes[-2]
                change = current_price - prev_price
                change_pct = (change / prev_price *
                              100) if prev_price != 0 else 0.0

                result[symbol] = StockPriceData(
                    price=round(current_price, 2),
                    change=round(change, 2),
                    changePercent=round(change_pct, 2),
                ).model_dump()

            except Exception as e:
                print(f"Error fetching {symbol}: {e}")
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
