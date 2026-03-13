# shortvol

<p align="center">
EN | <a href="README_CN.md">中文</a>
</p>

Typically, implied volatility is equal to or significantly higher than realized volatility, but this does not imply that shorting volatility is always profitable. This phenomenon may arise from: (i) Selling implied volatility is equivalent to selling insurance, which entails a risk premium. (ii) Events that are reasonable but have never occurred may still happen, and purely historical-based forecasts cannot capture them. (iii) Market microstructure can cause implied volatility to be biased high. Therefore, it is necessary to acknowledge the existence of spreads and use forecasts to assess whether options carry a volatility premium.

<p align="center">
  <img src="docs/images/RV_vs_IV.png" alt="RV vs IV" width="500">
</p>

This project employs HAR-family models (HAR, HARJ, SHAR, CHAR, HARQ) and RNN-family models (RNN, LSTM, GRU) to forecast the realized volatility of the SSE 50 ETF (retrained quarterly), and integrates the predictions of these models using a Markov state transition mechanism that accounts for the volatility regime. T+1 variance risk premia are inferred from volatility forecasts and compared with historical quantiles to generate timing signals:

$$
\mathrm{Signal}_t = \begin{cases} 
1, & \mathrm{if~}IV_t-RV_{pred}>Q_{0.25} \\ 
0, & \mathrm{otherwise}
\end{cases}
$$

Here, $Q_{0.25} = \mathrm{quantile}(IV_i - RV_{i+1}, 0.25)$ denotes the historical quantile threshold. Based on this signal, one unit of at-the-money straddle with a maturity of 15–60 days is sold, and positions are adjusted according to new contracts if the holding period exceeds 10 trading days.
<p align="center">
  <img src="docs/images/Strategy.png" alt="Strategy" width="500">
</p>

## Guide
This project uses [uv](https://github.com/astral-sh/uv) for environment management. For installation and configuration of uv, please refer to its official documentation. After activating the uv environment, run the following commands in the project directory to setup the environment.
```python
uv sync
```
Although the project repository does not include the full dataset, the first 5 rows are provided as an example to illustrate the required data format, stored in the [data](data) folder at the root directory. The dataset must include at minimum: daily option market data and basic information, one-minute (or five-minute) and daily market data for the underlying asset, implied volatility data, risk-free rate data, and trading calendar information. All model- and strategy-related code is placed in the [src](src) folder, with configuration managed via [config.yaml](config.yaml). The [pipeline.ipynb](pipline.ipynb) notebook provides an example of usage, and the latest trading signals can be obtained by executing: (in this notebook)
```python
calendar = TradeCalendar()
# `data` must include the lastest observation
strategy = Straddle(data, calendar)
strategy.run(start_date, target_date)
print(strategy.get_signal(target_date))
```
Additionally, this project uses [ONNX](https://onnxruntime.ai/) to manage inference models. After running the notebook, the models will be exported and saved in the ckpt folder.

## Reference
- Andersen, T. G., & Bollerslev, T. (1997). Intraday periodicity and volatility persistence in financial markets. *Journal of empirical finance*, *4*(2-3), 115-158.
- Andersen, T. G., Bollerslev, T., & Diebold, F. X. (2007). Roughing it up: Including jump components in the measurement, modeling, and forecasting of return volatility. *The review of economics and statistics*, *89*(4), 701-720.
- Bollerslev, T., Patton, A. J., & Quaedvlieg, R. (2016). Exploiting the errors: A simple approach for improved volatility forecasting. *Journal of econometrics*, *192*(1), 1-18.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of financial econometrics*, *7*(2), 174-196.
- Chung, J., Gulcehre, C., Cho, K., & Bengio, Y. (2014). Empirical evaluation of gated recurrent neural networks on sequence modeling. *arXiv preprint arXiv:1412.3555*.
- Elman, J. L. (1990). Finding structure in time. *Cognitive science*, *14*(2), 179-211.
- Graves, A. (2012). Long short-term memory. *Supervised sequence labelling with recurrent neural networks*, 37-45.
- Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. *Econometrica: Journal of the econometric society*, 357-384.
- Patton, A. J., & Sheppard, K. (2015). Good volatility, bad volatility: Signed jumps and the persistence of volatility. *Review of Economics and Statistics*, *97*(3), 683-697.
- Sinclair, E. (2013). *Volatility trading*. John Wiley & Sons.