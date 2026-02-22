# pyright: reportUnknownParameterType = false
# pyright: reportMissingParameterType = false
# pyright: reportUnknownArgumentType = false
# pyright: reportUnknownVariableType = false
# pyright: reportUnknownMemberType = false
# pyright: reportUnusedCallResult = false

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

class BlackScholesEngine:
    """
    A calculator for European Option prices and Deltas using 
    the Black-Scholes-Merton model (includes dividend yield).
    """
    
    @staticmethod
    def calculate_d1(S, K, T, r, q, sigma_imp):    
        # We add a tiny epsilon to T to prevent division by zero at maturity
        T_adj = max(T, 1e-8)  
        return (np.log(S / K) + (r - q + 0.5 * sigma_imp**2) * T_adj) / (sigma_imp * np.sqrt(T_adj))  

    @staticmethod
    def calculate_d2(d1, T, sigma_imp):
        T_adj = max(T, 1e-8)
        return d1 - sigma_imp * np.sqrt(T_adj)

    @classmethod
    def price(cls, S, K, T, r, q, sigma_imp, option_type='call'):
        d1 = cls.calculate_d1(S, K, T, r, q, sigma_imp)  
        d2 = cls.calculate_d2(d1, T, sigma_imp)
        
        if option_type.lower() == 'call':
            return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        else: # Put
            return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)

    @classmethod
    def delta(cls, S, K, T, r, q, sigma_imp, option_type='call'):
        d1 = cls.calculate_d1(S, K, T, r, q, sigma_imp)
        
        if option_type.lower() == 'call':
            return np.exp(-q * T) * norm.cdf(d1)
        else: # Put
            return np.exp(-q * T) * (norm.cdf(d1) - 1)


def generate_gbm_paths(S0, T, mu, sigma, q, N, m):
    """
    Generates m paths of stock prices using Geometric Brownian Motion.
    
    Returns:
        numpy.ndarray: A 2D array of shape (m, N+1)
    """
    dt = T / N
    
    # 1. Generate all random shocks at once for speed (m paths by N steps)
    Z = np.random.standard_normal((m, N)) #m simulations (rows) of size N (columns)
    
    # 2. Calculate the deterministic drift and the stochastic diffusion
    drift = (mu - q - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt) * Z
    
    # 3. Calculate log returns for each step
    log_returns = drift + diffusion
    
    # 4. Sum the log returns over time to get the cumulative log price change
    # We add a column of zeros at the beginning to represent t=0 (where S=S0)
    cum_log_returns = np.cumsum(log_returns, axis=1)
    cum_log_returns = np.insert(cum_log_returns, 0, 0, axis=1)
    
    # 5. Convert log prices back to actual prices
    paths = S0 * np.exp(cum_log_returns)
    
    return paths

def simulate_decoupled_hedging(paths, K, T, r, q, sigma_imp, option_type, n_hedge):
    m, n_path_points = paths.shape
    N_path = n_path_points - 1
    dt_path = T / N_path
    
    # Calculate how many path steps occur between each hedge
    # Example: If N_path=100 and n_hedge=10, we hedge every 10 steps.
    step_gap = N_path // n_hedge 
    
    cash_account = np.zeros(m)
    current_delta = np.zeros(m)
    
    # --- INITIALIZATION (t=0) ---
    S0 = paths[:, 0]
    v0 = BlackScholesEngine.price(S0, K, T, r, q, sigma_imp, option_type)
    current_delta = BlackScholesEngine.delta(S0, K, T, r, q, sigma_imp, option_type)
    cash_account = v0 - (current_delta * S0)
    
    # --- THE LOOP ---
    for t_idx in range(1, N_path + 1):
        St = paths[:, t_idx]
        tau = T - (t_idx * dt_path)
        
        # 1. Update Cash (Every step the bank collects interest and dividends)
        cash_account *= np.exp(r * dt_path)
        cash_account += current_delta * St * (np.exp(q * dt_path) - 1)
        
        # 2. Rebalance ONLY if we are at a hedge interval
        # We don't hedge at the very last step (maturity), we liquidate instead.
        if t_idx % step_gap == 0 and t_idx < N_path:
            new_delta = BlackScholesEngine.delta(St, K, tau, r, q, sigma_imp, option_type)
            cash_account -= (new_delta - current_delta) * St
            current_delta = new_delta
            
    # --- MATURITY (t=T) ---
    ST = paths[:, -1]
    payoff = np.maximum(ST - K, 0) if option_type == 'call' else np.maximum(K - ST, 0)
    
    terminal_pnl = cash_account + (current_delta * ST) - payoff
    return terminal_pnl, payoff
        
    # --- STEP N: MATURITY (t = T) ---
    ST = paths[:, -1]
    # Final interest accrual for the last period
    cash_account *= np.exp(r * dt)
    # Final dividend accrual for the last period
    cash_account += current_delta * ST * (np.exp(q * dt) - 1)
    
    # Calculate Option Payoff (what we owe the buyer)
    if option_type == 'call':
        payoff = np.maximum(ST - K, 0)
    else:
        payoff = np.maximum(K - ST, 0)
        
    # Final P&L: Cash + Value of Shares held - Payoff
    terminal_pnl = cash_account + (current_delta * ST) - payoff
    
    return terminal_pnl, payoff


def analyze_simulation_results(terminal_pnl, payoffs):
    """
    Aggregates the raw results into the metrics required by the assignment
    and prepares data for visualization.
    """
    
    # 1. Calculate the core requirements of the assignment
    metrics = {
        "Average Option Payoff": np.mean(payoffs),
        "Average Terminal P&L": np.mean(terminal_pnl),
        "P&L Standard Deviation (Hedging Error)": np.std(terminal_pnl),
        "Max Loss": np.min(terminal_pnl),
        "Max Gain": np.max(terminal_pnl)
    }
    
    # 2. Convert to a DataFrame for clean display in Streamlit
    df_metrics = pd.DataFrame(list(metrics.items()), columns=["Metric", "Value"])
    
    return df_metrics, terminal_pnl


def plot_pnl_distribution(terminal_pnl):
    """
    Creates a histogram showing the distribution of P&L across all paths.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plotting the histogram of P&L
    ax.hist(terminal_pnl, bins=50, color='skyblue', edgecolor='black', alpha=0.7)  
    
    # Add a vertical line at 0 to show the break-even point
    ax.axvline(0, color='red', linestyle='--', label='Break-even (0 P&L)')
    
    ax.set_title("Distribution of Terminal P&L (Hedging Errors)")
    ax.set_xlabel("P&L ($)")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    return fig


def plot_paths(paths, T, m_to_plot=10):
    """
    Plots a subset of the simulated paths.
    """
    m, N_plus_1 = paths.shape
    dt = T / (N_plus_1 - 1)
    
    # Create the time axis (0 to T)
    time_axis = np.linspace(0, T, N_plus_1)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot only a few paths (m_to_plot) so the chart isn't messy
    # We take the first 'm_to_plot' paths from the matrix
    ax.plot(time_axis, paths[:m_to_plot].T, lw=1, alpha=0.7)
    
    ax.set_title(f"Simulation of {m_to_plot} Geometric Brownian Motion Paths")
    ax.set_xlabel("Time (Years)")
    ax.set_ylabel("Stock Price ($S_t$)")
    ax.grid(True, linestyle='--', alpha=0.6)
    
    return fig


# --- Import our previously built phases ---
# (In a real app, these would be the functions we just wrote)

st.set_page_config(page_title="Delta Hedging Simulator", layout="wide")

def main():
    st.title("🎯 Black-Scholes Delta-Hedging Simulation")
    st.markdown("""
    This app simulates $m$ paths of a delta-hedged short option position. 
    Adjust the parameters in the sidebar to see how **hedging error** and **P&L** react.
    """)

    # --- SIDEBAR: INPUT PARAMETERS ---
    st.sidebar.header("Market & Option Parameters")
    S0 = st.sidebar.number_input("Initial Stock Price ($S_0$)", value=100.0)
    K = st.sidebar.number_input("Strike Price ($K$)", value=100.0)
    T = st.sidebar.slider("Time to Expiry (Years)", 0.1, 2.0, 1.0)
    r = st.sidebar.slider("Risk-free Rate ($r$)", 0.0, 0.15, 0.05)
    q = st.sidebar.slider("Dividend Yield ($q$)", 0.0, 0.10, 0.02)
    option_type = st.sidebar.selectbox("Option Type", ["Call", "Put"]).lower()

    st.sidebar.header("Volatility Settings")
    sigma_imp = st.sidebar.slider("Implied Vol ($\sigma_{imp}$)", 0.05, 1.0, 0.20)
    sigma_real = st.sidebar.slider("Realized Vol ($\sigma$)", 0.05, 1.0, 0.20)
    mu = st.sidebar.slider("Realized Drift ($\mu$)", -0.5, 0.5, 0.07)

    st.sidebar.header("Simulation Settings")
    N = st.sidebar.number_input("Number of price movements ($N$)", value=252)
    n_hedge = st.sidebar.number_input("Number of re-balance ($rebalances$)", value=252)
    m = st.sidebar.number_input("Number of Paths ($m$)", value=1000)

    # --- EXECUTION ---
    if st.sidebar.button("Run Simulation"):
        # 1. Generate Paths (Phase 2)
        paths = generate_gbm_paths(S0, T, mu, sigma_real, q, int(N), int(m))
        
        # 2. Run Hedging Loop (Phase 3)
        terminal_pnl, payoffs = simulate_decoupled_hedging(paths, K, T, r, q, sigma_imp, option_type, n_hedge)
        
        # 3. Aggregation & Analysis (Phase 4)
        metrics_df, _ = analyze_simulation_results(terminal_pnl, payoffs)

        # --- DISPLAY RESULTS ---
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Key Performance Metrics")
            st.table(metrics_df)
            
        with col2:
            st.subheader("Price Path Samples")
            fig_paths = plot_paths(paths, T, m_to_plot=10)
            st.pyplot(fig_paths)

        st.divider()

        st.subheader("P&L Analysis")
        fig_hist = plot_pnl_distribution(terminal_pnl)
        st.pyplot(fig_hist)
        
        st.info(f"💡 **Insight:** The standard deviation represents your 'hedging error'. "
                f"Try increasing $N$ to see it shrink!")

if __name__ == "__main__":
    main()
