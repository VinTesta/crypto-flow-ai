from config import CRYPTO_CURRENCIES, MAX_QUOTE, CAIXA_IDX
from math import log
from models.action import Action

class Wallet:
  def __init__(self, initial_budget):
    self.budget = initial_budget

  def get_budget(self):
    return self.budget

  def execute_order(self, action: Action, price):
    if action.side == "BUY":
      if self.budget[CAIXA_IDX] <= 0:
        return False

      buy_value = (
        action.amount 
        if action.amount <= self.budget[CAIXA_IDX] 
        else self.budget[CAIXA_IDX]
      )
      self.budget[CAIXA_IDX] -= buy_value
      self.budget[action.currency] += buy_value / price
    elif action.side == "SELL":
      if self.budget[action.currency] <= 0:
        return False
      
      sell_amount = (
        action.amount / price
        if action.amount / price <= self.budget[action.currency] 
        else self.budget[action.currency]
      )
      self.budget[action.currency] -= sell_amount
      self.budget[CAIXA_IDX] += sell_amount * price
    return True

  def portfolio_value(self, market_price):
    total = self.budget[CAIXA_IDX]
    total += sum(
      market_price[f"{crypto}_price"] * self.budget[crypto]
      for crypto in CRYPTO_CURRENCIES
    )

    return total
  
  def calculate_reward(
      self, 
      previous_total, 
      new_total, 
      fee=0
  ):
    if previous_total <= 0 or new_total <= 0:
      return -fee

    return log(new_total / previous_total) - fee
    
