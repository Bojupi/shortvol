# shortvol

<p align="center">
<a href="README.md">EN</a> | 中文
</p>

通常，隐含波动率往往等于或显著高于已实现波动率，但这并不意味着做空波动率总是有利。这一现象可能源于：①卖出隐含波动率相当于卖出保险，包含风险溢价；②历史未出现的事件可能在未来发生，而单纯基于历史数据无法捕捉；③市场微观结构助长隐含波动率偏高。因此，需要承认价差的存在并结合预测结果判断期权是否存在波动率溢价。

<p align="center">
  <img src="docs/images/RV_vs_IV.png" alt="RV vs IV" width="500">
</p>

本项目使用HAR族模型（HAR、HARJ、SHAR、CHAR、HARQ）及RNN族模型（RNN、LSTM、GRU）预测上证50ETF已实现波动率（每季度重新训练），并通过马尔可夫状态转移机制结合波动率环境整合各模型预测结果。基于波动率预测，形成对未来方差溢价的初步判断，并结合历史方差溢价分位数形成择时信号：

$$
\mathrm{Signal}_t = \begin{cases} 
1, & \mathrm{if~}IV_t-RV_{pred}>Q_{0.25} \\ 
0, & \mathrm{otherwise}
\end{cases}
$$

其中， $Q_{0.25} = \mathrm{quantile}(IV_i - RV_{i+1}, 0.25)$ 为历史分位数阈值。基于该信号，卖出1手平值跨式组合（到期天数15–60天）。持有期超过10个交易日时，根据新合约重新调整头寸。
<p align="center">
  <img src="docs/images/Strategy.png" alt="Strategy" width="500">
</p>

## 指南
本项目使用[uv](https://github.com/astral-sh/uv)进行环境管理。关于uv的安装与配置，请参考其官方文档说明。在激活uv环境后，在项目目录下运行以下命令即可完成环境配置
```python
uv sync
```
项目文件中，虽无法提供完整数据，但仍提供了head(5)作为示例以说明数据格式要求，放在根目录的[data](data)文件夹下。数据至少应包括：期权的日行情数据及基本信息数据，标的资产的 1 分钟（或 5 分钟）频以及日频行情数据，隐含波动率数据，无风险利率数据，以及交易日历信息。模型和策略相关代码均放在[src](src)文件夹下，配置文件为[config.yaml](config.yaml)。[pipline.ipynb](pipline.ipynb)给出应用示例。若要获取最新交易信号可通过在该notebook内运行得到：
```python
calendar = TradeCalendar()
# `data` must include the lastest observation
strategy = Straddle(data, calendar)
strategy.run(start_date, target_date)
print(strategy.get_signal(target_date))
```
另外，本项目使用[ONNX](https://onnxruntime.ai/)管理推理模型，运行notebook后会导出保存在ckpt文件夹下。

## 参考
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