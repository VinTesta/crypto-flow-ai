import random

import numpy as np
import pandas as pd

from config import ACTIONS, AGENT_CONFIG, CAIXA_IDX, CRYPTO_CURRENCIES, QL_CONFIG, SESSION_CONFIG
from models.environment import Environment
from models.wallet import Wallet


def set_seed(seed=None):
  if seed is None:
    return

  random.seed(seed)
  np.random.seed(seed)


def split_market_data(market_prices, split_ratio=None):
  ratio = split_ratio if split_ratio is not None else SESSION_CONFIG["TRAIN_TEST_SPLIT"]
  split_index = int(len(market_prices) * ratio)

  return (
    market_prices.iloc[:split_index].reset_index(drop=True),
    market_prices.iloc[split_index:].reset_index(drop=True)
  )


def train_agent(agent, market_prices, episodes=None):
  set_seed(QL_CONFIG.get("SEED"))
  episode_count = episodes if episodes is not None else SESSION_CONFIG["TRAINING_EPISODE"]
  environment = Environment(market_prices)
  history = []

  for episode in range(episode_count):
    result = environment.run_episode(agent=agent, training_mode=True)
    agent.decay_exploration()
    history.append({
      "episode": episode + 1,
      "portfolio_value": result["portfolio_value"],
      "total_reward": result["total_reward"],
      "invalid_actions": result["invalid_actions"],
      "exploration_rate": agent.get_exploration_rate()
    })

  return pd.DataFrame(history)


def evaluate_agent(agent, market_prices):
  environment = Environment(market_prices)
  state = environment.reset()
  values = []
  invalid_actions = 0
  total_reward = 0

  while True:
    action_id = agent.get_action(state=state, use_epsilon=False)
    next_state, reward, done, info = environment.step(action_id)
    total_reward += reward
    invalid_actions += 0 if info["success"] else 1
    values.append(info["portfolio_value"])
    state = next_state

    if done:
      break

  return {
    "values": values,
    "final_value": values[-1] if values else AGENT_CONFIG["INITIAL_STATE"][CAIXA_IDX],
    "total_reward": total_reward,
    "invalid_actions": invalid_actions,
    "max_drawdown": max_drawdown(values)
  }


def baseline_values(market_prices):
  initial_cash = AGENT_CONFIG["INITIAL_STATE"][CAIXA_IDX]
  baselines = {
    "hold_usd": [initial_cash for _ in range(len(market_prices))]
  }

  for crypto in CRYPTO_CURRENCIES:
    initial_price = market_prices[f"{crypto}_price"].iloc[0]
    amount = initial_cash / initial_price
    baselines[f"buy_and_hold_{crypto}"] = [
      amount * price for price in market_prices[f"{crypto}_price"]
    ]

  baselines["random"] = random_strategy_values(market_prices)

  return baselines


def random_strategy_values(market_prices):
  set_seed(QL_CONFIG.get("SEED"))
  environment = Environment(market_prices)
  environment.reset()
  values = []

  while True:
    action_id = random.randint(0, len(ACTIONS) - 1)
    _, _, done, info = environment.step(action_id)
    values.append(info["portfolio_value"])

    if done:
      break

  return values


def summarize_evaluation(agent, market_prices):
  result = evaluate_agent(agent=agent, market_prices=market_prices)
  baselines = baseline_values(market_prices)

  summary = {
    "q_learning": {
      "final_value": result["final_value"],
      "max_drawdown": result["max_drawdown"],
      "invalid_actions": result["invalid_actions"]
    }
  }

  for name, values in baselines.items():
    summary[name] = {
      "final_value": values[-1],
      "max_drawdown": max_drawdown(values),
      "invalid_actions": None
    }

  return summary


def max_drawdown(values):
  peak = None
  worst = 0

  for value in values:
    peak = value if peak is None else max(peak, value)
    if peak > 0:
      worst = min(worst, (value - peak) / peak)

  return worst
