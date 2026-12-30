# LSTM + Reinforcement Learning Trading Agent

A reinforcement learning agent that learns when to be **long or in cash** on a single asset (NIFTY 50 by default). It uses **Recurrent PPO** with an LSTM policy (`sb3-contrib`). The agent is trained on historical daily prices, its best checkpoint is chosen on a validation period, and it is then backtested on unseen data against simple baselines.

Everything is in one notebook: [lstm-rl-code-for-trading.ipynb](lstm-rl-code-for-trading.ipynb). It runs locally or on Kaggle.

## How it works

1. **Data**: daily OHLCV data is downloaded from Yahoo Finance. The notebook tries Yahoo's chart API first and falls back to `yfinance`. You can also load your own CSV or generate synthetic data for offline testing.
2. **Features** (no lookahead: each value uses only data up to day *t*):
   - Log returns over 1, 5 and 20 days
   - 20-day volatility
   - RSI(14)
   - MACD histogram
   - Distance from the 20- and 50-day SMAs
   - Volume z-score

   The features are standardized using statistics from the training set only.
3. **Time-based split**:
   - Train: start → 2020-12-31
   - Validation: 2021 → 2022
   - Test: 2023 → today
4. **Environment** (`TradingEnv`, Gymnasium):
   - Actions: `SELL` (go to cash), `HOLD`, `BUY` (go long)
   - Observation: the market features plus the current position and unrealized P&L
   - Reward: the daily log return in %, after a 0.15% cost on each trade
5. **Training**: `RecurrentPPO("MlpLstmPolicy")` with 4 parallel environments and random 252-day episodes. A callback backtests the agent on the validation set at regular intervals and saves the model that beats buy & hold by the widest margin.
6. **Evaluation**: the best model is compared on the test set with **Buy & hold**, an **SMA 20/50 crossover** and a **Random** policy.

## Disclaimer

This project is for educational and research purposes only. It is not financial advice. Backtest results do not guarantee future performance.
