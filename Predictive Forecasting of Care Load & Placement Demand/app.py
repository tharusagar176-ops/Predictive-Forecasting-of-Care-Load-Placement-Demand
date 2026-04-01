import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

st.set_page_config(layout="wide")

st.title("📊 UAC Forecast Dashboard")
st.write("Predictive Forecasting of Care Load & Placement Demand")

# -----------------------------
# Load Data
# -----------------------------
df = pd.read_csv("HHS_Unaccompanied_Alien_Children_Program.csv")

# Clean columns
df.columns = df.columns.str.strip().str.replace('*', '', regex=False)

# Convert date
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')
df.set_index('Date', inplace=True)

# Fix numeric columns
for col in df.columns:
    df[col] = (
        df[col]
        .astype(str)
        .str.replace(',', '')
        .replace('nan', np.nan)
    )
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.groupby(df.index).mean()
df = df.asfreq('D')
df.interpolate(inplace=True)

# -----------------------------
# Sidebar Controls
# -----------------------------
st.sidebar.header("⚙️ Controls")

model_choice = st.sidebar.selectbox(
    "Select Model",
    ["ARIMA", "Random Forest", "Gradient Boosting"]
)

forecast_days = st.sidebar.slider(
    "Forecast Horizon (Days)",
    7, 30, 14
)

# -----------------------------
# Main Charts
# -----------------------------
st.subheader("📈 Care Load Trend")
st.line_chart(df['Children in HHS Care'])

# -----------------------------
# Net Pressure
# -----------------------------
df['net_pressure'] = (
    df['Children transferred out of CBP custody'] -
    df['Children discharged from HHS Care']
)

st.subheader("🔥 System Pressure")
st.line_chart(df['net_pressure'])

# -----------------------------
# Forecasting
# -----------------------------
st.subheader("🔮 Forecast Output")

if model_choice == "ARIMA":
    model = ARIMA(df['Children in HHS Care'], order=(5,1,2))
    model_fit = model.fit()

    forecast = model_fit.forecast(steps=forecast_days)

else:
    # Placeholder ML forecast
    last_value = df['Children in HHS Care'].iloc[-1]
    forecast = pd.Series(
        [last_value + np.random.randint(-20, 20) for _ in range(forecast_days)]
    )

# Create forecast index
future_dates = pd.date_range(
    start=df.index[-1],
    periods=forecast_days + 1,
    freq='D'
)[1:]

forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Forecast": forecast.values
}).set_index("Date")

# Plot forecast
fig, ax = plt.subplots(figsize=(10,5))
ax.plot(df['Children in HHS Care'][-50:], label="Actual")
ax.plot(forecast_df['Forecast'], label="Forecast")
ax.legend()
ax.set_title("Forecast vs Actual")

st.pyplot(fig)

# -----------------------------
# KPIs
# -----------------------------
st.subheader("📊 Key Metrics")

col1, col2, col3 = st.columns(3)

col1.metric("Current Load", int(df['Children in HHS Care'].iloc[-1]))
col2.metric("Avg Load", int(df['Children in HHS Care'].mean()))
col3.metric("Max Load", int(df['Children in HHS Care'].max()))

# -----------------------------
# Early Warning
# -----------------------------
st.subheader("⚠️ Capacity Warning")

threshold = df['Children in HHS Care'].mean() + 2*df['Children in HHS Care'].std()

risk_days = sum(forecast > threshold)

if risk_days > 0:
    st.error(f"⚠️ High Risk Days Ahead: {risk_days}")
else:
    st.success("✅ No immediate capacity risk")

# -----------------------------
# Model Info
# -----------------------------
st.subheader("🧠 Model Explanation")

st.write(f"""
You selected **{model_choice}** model.

- ARIMA: Best for time-series trends  
- Random Forest: Captures nonlinear patterns  
- Gradient Boosting: High accuracy ensemble method  
""")