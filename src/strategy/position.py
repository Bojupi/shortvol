from datetime import datetime

class Position:
    """
    Single instrument position.
    """

    def __init__(self):
        self.size = 0
        self.code = None
        self.date = None

    def build(self, code: str, price: float, size: int, date: datetime, short: bool = False, margin: float = 0) -> None:
        """build a position."""

        self.size = size
        self.pre_size = size

        self.price = price
        self.pre_price = price

        if short:
            self.side = -1
            self.margin = margin
        else:
            self.side = 1
            self.margin = 0
        self.pre_margin = self.margin

        self.code = code
        self.date = date
    
    def tvalue(self) -> float:
        """Return total position value (include margin)."""
        return self.side * self.price * self.size + self.margin * self.size
    
    def pre_tvalue(self) -> float:
        """Return previous total position value (include margin)."""
        return self.side * self.pre_price * self.pre_size + self.pre_margin * self.size

    def nvalue(self) -> float:
        """Return net position value."""
        return self.side * self.price * self.size

    def pre_nvalue(self) -> float:
        """Return previous net value."""
        return self.side * self.pre_price * self.pre_size
    
    def update(self, price, size = None, margin = None) -> None:

        self.pre_price = self.price
        self.price = price

        if not self.side:
            self.pre_margin = self.margin
            self.margin = margin

        if size != None:
            self.pre_size = self.size
            self.size = size
    
    def empty(self) -> bool:
        return self.size == 0
    
    def duration(self, date: datetime) -> int:
        """Holding days since build."""
        return (date - self.date).days
    
    def clean(self) -> None:
        """Reset position."""
        self.__init__()