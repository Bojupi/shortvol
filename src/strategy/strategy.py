from datetime import datetime

import pandas as pd
from tqdm import tqdm

from src.strategy.position import Position
from src.strategy.market import Market, TradeCalendar

class Strategy:

    def __init__(self, calendar: TradeCalendar):
        self.calendar = calendar
        self.record = {}

    def get_signal(self) -> tuple[bool, list[dict[str, int]]] | None:
        pass

    def execute(self, date: datetime) -> dict:
        pass

    def run(self, start_date: str, end_date: str) -> dict:
        pass


class Straddle(Strategy):
    """Short straddle strategy."""

    def __init__(self, volatility: pd.DataFrame, calendar: TradeCalendar):
        super().__init__(calendar)

        self.volatility = volatility.set_index("date")

        self.call = Position()
        self.put = Position()
        self.calendar = calendar
    
    def __no_position(self) -> bool:
        """Return True if no position held."""
        if (self.call.empty()) and (self.put.empty()):
            return True
        else:
            return False
        
    def get_signal(self, date: datetime)  -> tuple[bool, tuple[tuple[str, int]]] | None:
        """Generate signal."""
        spread = self.volatility.loc[[date]].eval("iv - pred").item()
        threshold = self.volatility.loc[
            date - pd.Timedelta(days=int(365 * 0.5)):
            date - pd.Timedelta(days=1)
        ].eval("iv - rv_1d").quantile(0.25)

        if spread > threshold:
            if self.__no_position():
                m = Market(date, self.calendar)
                atm = m.liq_atm()
                if atm is None:
                    return None
                else:
                    return (False, ((atm[0], 10000), (atm[1], 10000)))
            else:
                if self.call.duration(date) < 10:
                    return None
                else:
                    m = Market(date, self.calendar)
                    atm = m.liq_atm()
                    if atm is None:
                        return None
                    else:
                        return (False, ((atm[0], 10000), (atm[1], 10000)))
        else:
            if self.__no_position():
                return None
            else:
                return (True, ((self.call.code, self.call.size), (self.put.code, self.put.size)))
    
    def __update_position(self, m: Market) -> None:
        """Update position with market data."""

        call = m.call.loc[m.call.code == self.call.code].iloc[0]
        self.call.update(
            price=call["open"],
            size=self.call.size,
            margin=m.margin(call)
        )

        put = m.put.loc[m.put.code == self.put.code].iloc[0]
        self.put.update(
            price=put["open"],
            size=self.put.size,
            margin=m.margin(put)
        )
    
    def __build_position(self, m: Market, order: tuple) -> None:
        """Build new positions."""

        call = m.call.loc[m.call.code == order[0][0]].iloc[0]
        self.call.build(
            code=order[0][0],
            price=call["open"],
            size=order[0][1],
            date=m.date,
            short=True,
            margin=m.margin(call)
        )

        put = m.put.loc[m.put.code == order[1][0]].iloc[0]
        self.put.build(
            code=order[1][0],
            price=put["open"],
            size=order[1][1],
            date=m.date,
            short=True,
            margin=m.margin(call)
        )

    def __update_return(self, fee: int = 0) -> float:
        """Compute daily return."""
        pnl = (self.call.nvalue() + self.put.nvalue() - (self.call.pre_nvalue() + self.put.pre_nvalue())) - fee
        book = self.call.pre_tvalue() + self.put.pre_tvalue()
        if book == 0:
            return 0
        return pnl / book
    
    def execute(self, date: datetime) -> dict:
        """Execute trades and update PnL."""

        m = Market(date, self.calendar)
        signal = self.get_signal(self.calendar.prev(date))

        if signal is not None:
            match signal[0]:
                case False: 
                    if self.__no_position():
                        res = {"ret": 0, "signal": signal}
                    else:
                        self.__update_position(m)
                        ret = self.__update_return(fee=2*2)
                        res = {"ret": ret, "signal": signal}
                    self.__build_position(m, signal[1])
                    return res
                case True:
                    self.__update_position(m)
                    ret = self.__update_return(fee=2*2)
                    self.call.clean()
                    self.put.clean()
                    return {"ret": ret, "signal": signal}
        else:
            if self.__no_position():
                return {"ret": 0, "signal": signal}
            else:
                self.__update_position(m)
                ret = self.__update_return()
                return {"ret": ret, "signal": signal}
    
    def run(self, start_date: str, end_date: str) -> dict:
        """Backtest strategy."""
        start_date = datetime.strptime(start_date, "%Y-%m-%d")
        end_date = datetime.strptime(end_date, "%Y-%m-%d")
        dates = list(self.calendar.iter(start_date, end_date))
        pbar = tqdm(dates, total=len(dates))
        for date in pbar:
            pbar.set_description(f"Backtesting {date.strftime('%Y-%m-%d')}")
            self.record[pd.to_datetime(date)] = self.execute(date)
        return self.record