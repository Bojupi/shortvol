import bisect
from datetime import datetime

import pandas as pd

class TradeCalendar:
    """
    Trading calendar for querying open dates.
    """

    def __init__(self):
        self.calendar = pd.read_parquet(
            path="data/calendar.parquet", 
            filters=[
                ("is_open", "==", True)
            ]
        )["date"].tolist()
        
    def next(self, date: datetime) -> datetime:
        """Next trade date."""
        idx = bisect.bisect_right(self.calendar, date)
        if idx < len(self.calendar):
            return self.calendar[idx].to_pydatetime()
    
    def prev(self, date: datetime) -> datetime | str:
        """Previous trade date."""
        idx = bisect.bisect_left(self.calendar, date)
        if idx > 0:
            return self.calendar[idx - 1].to_pydatetime()
        return None
    
    def is_open(self, date: datetime) -> bool:
        """Check whether the market is open on date."""
        if date in self.calendar:
            return True
        else:
            return False
    
    def iter(self, start: datetime, end: datetime = None):
        """Iterate trading dates from start to end."""
        idx = bisect.bisect_left(self.calendar, start)
        while idx < len(self.calendar):
            current = self.calendar[idx].to_pydatetime()
            if end and current > end:
                break
            yield current
            idx += 1

class Market:
    """
    Market snapshot for a trading date.
    """

    def __init__(self, date: datetime, calendar: TradeCalendar):
        self.date = date
        self.call, self.put = self.__opt_in_mkt()
        self.underlying = self.__underlying()
        self.iv = self.__implied_volatility()
        self.rf = self.__rf()
        self.calendar = calendar
    
    def __opt_in_mkt(self):
        """"Load option contracts and daily data."""

        contract = pd.read_parquet(
            path="data/option/basic.parquet", 
            filters=[
                ("list_date", "<=", self.date),
                ("delist_date", ">=", self.date)
            ]
        )

        prcvol = pd.read_parquet(
            path="data/option/daily",
            filters=[
                ("date", "==", self.date),
            ]
        )

        data = prcvol.merge(contract, on="code", how="left")

        call = data.loc[data["call_put"] == "C"].copy().reset_index(drop=True)
        put = data.loc[data["call_put"] == "P"].copy().reset_index(drop=True)

        return call, put
    
    def liq_atm(self) -> list[str] | None:
        """Return the most liquid ATM call/put pair (ttm \in (15, 60))."""
        liq_call = self.call.loc[(self.ttm(self.call) > 15) & (self.ttm(self.call) < 60)]
        if liq_call.empty:
            return None
        call_atm_code = self.call.loc[abs(self.moneyness(liq_call) - 1).idxmin()].code
        if (self.call.loc[self.call.code == call_atm_code].delist_date.item() - self.calendar.next(self.calendar.next(self.date))).days < 15:
            return None
        put_atm_code = self.pair()[call_atm_code]
        return [call_atm_code, put_atm_code]
    
    def next(self):
        """Return Market of next trading date."""
        return Market(self.calendar.next(self.date))

    def prev(self):
        """Return Market of previous trading date."""
        return Market(self.calendar.next(self.date))
    
    def __underlying(self) -> pd.DataFrame:
        """Load underlying asset data."""
        return pd.read_parquet(
            path="data/underlying/daily",
            filters=[
                ("date", "==", self.date)
            ]
        )

    def __implied_volatility(self) -> float :
        """Load implied volatility data."""
        return pd.read_parquet(
            path="data/volatility/iv",
            filters=[
                ("date", "==", self.date)
            ]
        )["iv"].item()

    def __rf(self) -> float:
        """Load 1Y rf rate."""
        return pd.read_parquet(
            path="data/rf",
            filters=[
                ("date", "==", self.date)
            ]
        )["1y"].item()

    def ttm(self, opt: pd.Series) -> int:
        """Time to maturity in days."""
        return (opt.delist_date - self.date).dt.days
    
    def moneyness(self, opt: pd.Series) -> pd.Series:
        """Return option moneyness."""
        return opt.exercise_price / self.underlying.close.item()
    
    def margin(self, opt: pd.Series) -> pd.Series:
        """Calculate option margin requirement."""
        if opt.call_put == "C":
            return opt.settle + max(0.12 * self.underlying.close.item() - max(opt.exercise_price - self.underlying.close.item(), 0), 0.07 * self.underlying.close.item())
        elif opt.call_put == "P":
            return min(opt.settle + max(0.12 * self.underlying.close.item() - max(self.underlying.close.item() - opt.exercise_price, 0), 0.07 * opt.exercise_price), opt.exercise_price)

    def pair(self) -> dict[str, str]:
        """Map call and put contracts of the same strike and ttm."""
        cross = self.call[["code", "name"]].merge(self.put[["code", "name"]], how="cross", suffixes=("_c", "_p"))
        map_= cross.loc[
            (cross.name_c.str[:15] == cross.name_p.str[:15]) &
            (cross.name_c.str[18:] == cross.name_p.str[18:])
        ][["code_c", "code_p"]]
        map_.columns = ["call", "put"]
        result = map_.set_index("call")["put"].to_dict()
        result.update(map_.set_index("put")["call"].to_dict())
        return result