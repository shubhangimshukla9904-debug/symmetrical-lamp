
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os
from datetime import datetime

st.set_page_config(layout="wide")

# ================= Synthetic 10Y Silicon =================

def generate_10y_silicon():
    np.random.seed(42)
    days = 2520
    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=days)
    price = 100
    prices = []
    vol = 0.01

    for i in range(days):
        drift = 0.0002*(120-price)
        season = 0.002*np.sin(2*np.pi*i/252)
        vol = 0.85*vol + 0.15*abs(np.random.normal(0,0.02))
        shock = np.random.choice([0, np.random.normal(0.08,0.03)], p=[0.97,0.03])
        ret = drift + season + np.random.normal(0,vol) + shock
        price = price*(1+ret)
        prices.append(price)

    df = pd.DataFrame({"Date":dates,"Close":prices})
    df["Open"] = df.Close.shift(1).fillna(df.Close)
    df["High"] = df[["Open","Close"]].max(axis=1)*(1+abs(np.random.normal(0,0.01,len(df))))
    df["Low"] = df[["Open","Close"]].min(axis=1)*(1-abs(np.random.normal(0,0.01,len(df))))
    return df

df = generate_10y_silicon()

def detect_patterns(data):
    out=[]
    for i in range(1,len(data)):
        p=data.iloc[i-1]
        c=data.iloc[i]
        if c.Close>c.Open and p.Close<p.Open and c.Close>p.Open:
            out.append("Bullish Engulfing")
        elif c.Close<c.Open and p.Close>p.Open and c.Open>p.Close:
            out.append("Bearish Engulfing")
        elif abs(c.Close-c.Open)<(c.High-c.Low)*0.1:
            out.append("Doji")
        else:
            out.append("None")
    return ["None"]+out

df["Pattern"]=detect_patterns(df)

returns=df.Close.pct_change().dropna()
mu=returns.mean()
sigma=returns.std()

def monte(start,mu,sigma,days,sims):
    paths=np.zeros((days,sims))
    paths[0]=start
    for t in range(1,days):
        shock=np.random.normal(mu,sigma,sims)
        paths[t]=paths[t-1]*(1+shock)
    return paths

st.sidebar.title("Silicon Risk Engine")
simulations=st.sidebar.slider("Monte Carlo Simulations",500,5000,2000)
forecast=st.sidebar.slider("Forecast Days",30,365,180)
disruption=st.sidebar.slider("Supply Disruption Probability",0.0,0.4,0.15)
lead_std=st.sidebar.slider("Lead Time Std (days)",5,40,15)

st.sidebar.subheader("Hedge Controls")
hedge_ratio = st.sidebar.slider("Futures Hedge Ratio",0.0,1.0,0.6)
strike_pct = st.sidebar.slider("Option Strike (% of spot)",80,120,95)/100
option_premium = st.sidebar.slider("Option Premium (%)",1,10,3)/100
diversify_weight = st.sidebar.slider("Secondary Supplier Weight",0.0,0.5,0.25)

tabs=st.tabs(["Price + Patterns","Monte Carlo","Supply Chain Risk","Hedge Simulator","Export & Download"])

with tabs[0]:
    fig=go.Figure(data=[go.Candlestick(x=df.Date,open=df.Open,high=df.High,low=df.Low,close=df.Close)])
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(df[["Date","Pattern"]].tail(25))

with tabs[1]:
    paths=monte(df.Close.iloc[-1],mu,sigma,forecast,simulations)
    st.line_chart(pd.DataFrame(paths[:,:40]))
    finals=paths[-1]
    st.bar_chart(pd.Series(finals))

with tabs[2]:
    VaR=np.percentile(finals,5)
    CVaR=finals[finals<=VaR].mean()
    delays=np.random.normal(35,lead_std,simulations)
    disruption_events=np.random.binomial(1,disruption,simulations)
    st.metric("VaR",round(VaR,2))
    st.metric("CVaR",round(CVaR,2))
    st.metric("Disruption",round(disruption_events.mean(),2))
    st.metric("Delay",round(delays.mean(),1))

with tabs[3]:
    spot = df.Close.iloc[-1]
    forward = spot*(1+mu*forecast)
    unhedged = finals
    futures = finals + hedge_ratio*(forward - finals)
    strike = spot*strike_pct
    option_payoff = np.maximum(strike-finals,0)-spot*option_premium
    options = finals + option_payoff
    secondary = finals*(1+np.random.normal(0.02,0.03,len(finals)))
    diversified = (1-diversify_weight)*finals + diversify_weight*secondary

    results = pd.DataFrame({
        "Unhedged":unhedged,
        "Futures":futures,
        "Options":options,
        "Diversified":diversified
    })

    st.line_chart(results.iloc[:200])
    st.bar_chart(results.mean())

with tabs[4]:
    st.header("Export & Download Center")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    export_df = pd.DataFrame({
        "Unhedged": unhedged,
        "Futures": futures,
        "Options": options,
        "Diversified": diversified,
        "Delay_Days": delays,
        "Disruption": disruption_events
    })

    csv_bytes = export_df.to_csv(index=False).encode("utf-8")

    summary_text = f"""Silicon Risk Hedge Summary
Timestamp: {timestamp}

Mean Final Price: {finals.mean():.2f}
VaR: {VaR:.2f}
CVaR: {CVaR:.2f}
Expected Delay: {delays.mean():.2f}
Disruption Probability: {disruption_events.mean():.2f}
"""

    st.download_button("⬇ Download CSV Simulation Log",csv_bytes,file_name=f"silicon_sim_{timestamp}.csv",mime="text/csv")
    st.download_button("⬇ Download Summary TXT",summary_text,file_name=f"silicon_summary_{timestamp}.txt",mime="text/plain")
