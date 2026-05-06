from pandas import DataFrame
from config import ACTIONS, AGENT_CONFIG, CAIXA_IDX, CRYPTO_CURRENCIES, ENVIROMENT_CONFIG
from models.wallet import Wallet

class Environment:
  def __init__(self, market_prices: DataFrame):
    self.market_prices = market_prices
    self.current_step = 0
    self.wallet = None

  def reset(self, initial_budget=None):
    budget = initial_budget.copy() if initial_budget is not None else AGENT_CONFIG["INITIAL_STATE"].copy()
    self.current_step = 0
    self.wallet = Wallet(initial_budget=budget)

    return self.get_state_key(t=self.current_step, wallet=self.wallet)
  
  def step(self, action_id):
    if self.wallet is None:
      self.reset()

    action = ACTIONS[action_id]
    previous_total = self.wallet.portfolio_value(self.get_market_price(self.current_step))
    success = True

    if action.side != "HOLD":
      price = self.get_price(crypto=action.currency, t=self.current_step)
      success = self.wallet.execute_order(action=action, price=price)

    done = self.is_done(self.current_step)
    next_step = self.current_step if done else self.current_step + 1
    fee = (
      ENVIROMENT_CONFIG["TRANSACTION_FEE_RATE"]
      if ENVIROMENT_CONFIG["PAY_FEES"] and action.side != "HOLD" and success
      else 0
    )

    if success:
      new_total = self.wallet.portfolio_value(self.get_market_price(next_step))
      reward = self.wallet.calculate_reward(
        previous_total=previous_total,
        new_total=new_total,
        fee=fee
      )
    else:
      new_total = previous_total
      reward = -ENVIROMENT_CONFIG["TRANSACTION_FEE_RATE"]

    self.current_step = next_step

    return (
      self.get_state_key(t=self.current_step, wallet=self.wallet),
      reward,
      done,
      {
        "action": action,
        "success": success,
        "portfolio_value": new_total,
        "fee": fee
      }
    )
  
  def run_episode(self, agent, training_mode=True):
    state = self.reset()
    total_reward = 0
    invalid_actions = 0
    steps = 0

    while True:
      action_id = agent.get_action(state=state, use_epsilon=training_mode)
      next_state, reward, done, info = self.step(action_id)

      if training_mode:
        agent.update_q_value(
          state=state,
          action=action_id,
          reward=reward,
          next_state=next_state,
          done=done
        )

      total_reward += reward
      invalid_actions += 0 if info["success"] else 1
      steps += 1
      state = next_state

      if done:
        break

    return {
      "total_reward": total_reward,
      "portfolio_value": self.wallet.portfolio_value(self.get_market_price(self.current_step)),
      "invalid_actions": invalid_actions,
      "steps": steps
    }
  
  def is_done(self, t: int):
    return t >= len(self.market_prices) - 2
  
  def get_fee(self, crypto: str, t: int):
    prices = self.market_prices[
      f"{crypto}_fees"
    ]
    current_price = prices.iloc[t]
    return current_price

  def get_market_state(self, t: int):
    state = {}
    for i in CRYPTO_CURRENCIES:
      state[i] = "stable"

    for crypto in CRYPTO_CURRENCIES:
      current_price = self.get_price(crypto=crypto, t=t)

      if t > 0:
        previous_price = self.get_price(crypto=crypto, t=t-1)
        price_diff = current_price - previous_price
        if price_diff / previous_price <= -0.10:
          state[crypto] = "bearish"
        elif price_diff / previous_price >= 0.10:
          state[crypto] = "bullish"

    return state

  def get_state(self, t: int, wallet):
    market_state = self.get_market_state(t)
    wallet_state = self.get_wallet_state(t=t, wallet=wallet)

    return {
      **{
        f"{crypto}_state": market_state[crypto]
        for crypto in CRYPTO_CURRENCIES
      },
      **wallet_state
    }
  
  def get_state_key(self, t: int, wallet):
    state = self.get_state(t=t, wallet=wallet)

    return tuple(
      [state[f"{crypto}_state"] for crypto in CRYPTO_CURRENCIES]
      + [state[f"{CAIXA_IDX}_state"]]
      + [state[f"{crypto}_position"] for crypto in CRYPTO_CURRENCIES]
    )
  
  def get_wallet_state(self, t: int, wallet):
    budget = wallet.get_budget()
    initial_cash = AGENT_CONFIG["INITIAL_STATE"][CAIXA_IDX]

    state = {
      f"{CAIXA_IDX}_state": self._bucket_cash(
        budget[CAIXA_IDX],
        initial_cash
      )
    }

    for crypto in CRYPTO_CURRENCIES:
      position_value = budget[crypto] * self.get_price(crypto=crypto, t=t)
      state[f"{crypto}_position"] = self._bucket_position(
        position_value,
        initial_cash
      )

    return state
  
  def _bucket_cash(self, cash, initial_cash):
    cash_ratio = cash / initial_cash

    if cash_ratio <= 0:
      return "no_usd"
    if cash_ratio < 0.25:
      return "low_usd"
    if cash_ratio < 0.75:
      return "medium_usd"
    return "high_usd"
  
  def _bucket_position(self, position_value, initial_cash):
    position_ratio = position_value / initial_cash

    if position_ratio <= 0:
      return "no_position"
    if position_ratio < 0.05:
      return "small_position"
    if position_ratio < 0.25:
      return "medium_position"
    return "large_position"
  
  def get_market_price(self, t: int):
    return self.market_prices.iloc[t]
  
  def get_price(self, crypto: str, t: int):
    prices = self.market_prices[
      f"{crypto}_price"
    ]
    current_price = prices.iloc[t]
    return current_price
