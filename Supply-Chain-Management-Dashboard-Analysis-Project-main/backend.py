from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import os

app = FastAPI()

# Allow all origins for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_FILE = "cleaned_supply_chain_data.csv"

def load_data():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"Dataset '{DATA_FILE}' not found.")
    df = pd.read_csv(DATA_FILE)
    # Convert infinite or NaN values to safe numeric values
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    return df
df = load_data()

@app.get("/")
def read_root():
    return {"message": "Supply Chain Backend is Running"}

@app.get("/all_data")
def get_all_data():
    return df.to_dict(orient="records")

@app.get("/forecast_demand/{product_id}")
def forecast_demand(product_id: str, months: int = 3):
    product_data = df[df["Product_ID"].astype(str).str.lower() == product_id.lower()]
    if product_data.empty:
        raise HTTPException(status_code=404, detail="Product ID not found")

    product_data = product_data.copy()
    product_data['Date'] = pd.to_datetime(product_data['Date'], errors='coerce')
    product_data = product_data.dropna(subset=['Date', 'Order_Demand'])

    daily = product_data.groupby('Date')['Order_Demand'].sum().reset_index().sort_values('Date')
    daily['Days'] = (daily['Date'] - daily['Date'].min()).dt.days

    X = daily[['Days']]
    y = daily['Order_Demand']

    model = LinearRegression()
    model.fit(X, y)

    future_days = np.array([X['Days'].max() + i for i in range(1, months + 1)]).reshape(-1, 1)
    forecast = model.predict(future_days).round().astype(int).tolist()

    return {"forecast_for_next_months": forecast}

@app.get("/optimize_inventory/{product_id}")
def optimize_inventory(product_id: str, holding_cost: float = 5.0, order_cost: float = 100.0):
    product_data = df[df["Product_ID"].astype(str).str.lower() == product_id.lower()]
    if product_data.empty:
        raise HTTPException(status_code=404, detail="Product ID not found")

    total_demand = product_data['Order_Demand'].sum()
    EOQ = int(np.sqrt((2 * total_demand * order_cost) / holding_cost))

    return {
        "total_demand": int(total_demand),
        "eoq": EOQ,
        "holding_cost": holding_cost,
        "order_cost": order_cost
    }

# Optional sentiment analysis endpoint if you have a comments/review column
from textblob import TextBlob

@app.get("/analyze_sentiment")
def analyze_sentiment(column: str = "Comments"):
    if column not in df.columns:
        raise HTTPException(status_code=400, detail=f"Column '{column}' not found in dataset")

    sentiments = []
    for text in df[column].dropna().astype(str):
        blob = TextBlob(text)
        sentiments.append(blob.sentiment.polarity)

    avg_sentiment = np.mean(sentiments)
    sentiment_type = "Positive" if avg_sentiment > 0 else "Negative" if avg_sentiment < 0 else "Neutral"

    return {
        "average_sentiment_score": round(avg_sentiment, 3),
        "overall_sentiment": sentiment_type
    }
