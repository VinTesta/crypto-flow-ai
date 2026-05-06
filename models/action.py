from decimal import Decimal

class Action:
  def __init__(
      self, 
      id: int,
      currency = "USD", 
      side = "HOLD", 
      amount = 0,
    ):
    self.id: int = id
    self.currency: str = currency
    self.side: str = side
    self.amount: Decimal = amount
