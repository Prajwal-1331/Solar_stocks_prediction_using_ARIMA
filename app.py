import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

# ------------------------------
# Load Data
# ------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv('solarstocksindia.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.set_index('Date')
    return df

df = load_data()

# ------------------------------
# Sidebar Controls
# ------------------------------
st.sidebar.title("📊 Stock Dashboard")

stocks = df['stock'].unique()
selected_stock = st.sidebar.selectbox("Select Stock", stocks)

forecast_days = st.sidebar.slider("Forecast Days", 5, 60, 10)

p = st.sidebar.slider("AR Order (p)", 0, 10, 5)
d = st.sidebar.slider("Differencing (d)", 0, 2, 0)
q = st.sidebar.slider("MA Order (q)", 0, 10, 0)

# ------------------------------
# Filter Data
# ------------------------------
st.title("📈 Solar Stocks Prediction Dashboard")

st_data = df[df['stock'] == selected_stock][['Close']].copy()

# Returns
st_data['Returns'] = st_data['Close'].pct_change()
st_data.dropna(inplace=True)

# ------------------------------
# Stationarity Check
# ------------------------------
st.subheader("📉 Stationarity Check (ADF Test)")

def check_stationarity(series):
    result = adfuller(series.dropna())
    return result

adf_result = check_stationarity(st_data['Close'])

st.write(f"ADF Statistic: {adf_result[0]:.4f}")
st.write(f"P-Value: {adf_result[1]:.4f}")

if adf_result[1] < 0.05:
    st.success("✅ Data is Stationary")
else:
    st.warning("⚠️ Data is NOT Stationary")

# ------------------------------
# ARIMA Model
# ------------------------------
st.subheader("🤖 ARIMA Forecast")

try:
    model = ARIMA(st_data['Close'], order=(p, d, q))
    model_fit = model.fit()

    forecast = model_fit.forecast(steps=forecast_days)

    future_dates = pd.date_range(
        start=st_data.index[-1],
        periods=forecast_days + 1,
        freq='B'
    )[1:]

    # ------------------------------
    # Plotly Chart
    # ------------------------------
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=st_data.index,
        y=st_data['Close'],
        mode='lines',
        name='Actual Price'
    ))

    fig.add_trace(go.Scatter(
        x=future_dates,
        y=forecast,
        mode='lines',
        name='Forecast',
        line=dict(dash='dash')
    ))

    fig.update_layout(
        title=f"{selected_stock} Stock Price Prediction",
        xaxis_title="Date",
        yaxis_title="Price",
        hovermode='x unified'
    )

    st.plotly_chart(fig, use_container_width=True)

    # ------------------------------
    # Metrics
    # ------------------------------
    st.subheader("📊 Key Insights")

    col1, col2, col3 = st.columns(3)

    col1.metric("Latest Price", f"{st_data['Close'].iloc[-1]:.2f}")
    col2.metric("Mean Return", f"{st_data['Returns'].mean():.4f}")
    col3.metric("Volatility", f"{st_data['Returns'].std():.4f}")

except Exception as e:
    st.error(f"Error in model: {e}")

# ------------------------------
# Raw Data View
# ------------------------------
with st.expander("🔍 View Raw Data"):
    st.dataframe(st_data.tail(100))
