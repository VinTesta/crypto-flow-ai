import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import AGENT_CONFIG, ACTIONS
from models.environment import Environment
from models.wallet import Wallet
from q_learning.agent import QLearningAgent
from q_learning.training import evaluate_agent, train_agent


def sample_prices():
  return pd.DataFrame({
    "SOL_price": [100, 112, 115, 90],
    "ETH_price": [1000, 900, 950, 980],
    "AAVE_price": [50, 50, 60, 55],
    "SOL_fees": [0, 0, 0, 0],
    "ETH_fees": [0, 0, 0, 0],
    "AAVE_fees": [0, 0, 0, 0]
  })


class QLearningTests(unittest.TestCase):
  def test_update_q_value_uses_q_learning_formula(self):
    agent = QLearningAgent(state_size=1, action_size=2, q_table_filename="test.pkl")
    agent.learning_rate = 0.5
    agent.discount_factor = 0.9
    agent.q_table[("s",)] = np.array([1.0, 2.0])
    agent.q_table[("n",)] = np.array([3.0, 4.0])

    agent.update_q_value(("s",), 0, 10.0, ("n",), done=False)

    self.assertAlmostEqual(agent.q_table[("s",)][0], 7.3)

  def test_terminal_state_does_not_bootstrap_future_q(self):
    agent = QLearningAgent(state_size=1, action_size=2, q_table_filename="test.pkl")
    agent.learning_rate = 0.5
    agent.discount_factor = 0.9
    agent.q_table[("s",)] = np.array([1.0, 2.0])
    agent.q_table[("n",)] = np.array([100.0, 200.0])

    agent.update_q_value(("s",), 0, 10.0, ("n",), done=True)

    self.assertAlmostEqual(agent.q_table[("s",)][0], 5.5)

  def test_wallet_buy_sell_and_reward(self):
    wallet = Wallet(initial_budget=AGENT_CONFIG["INITIAL_STATE"].copy())
    buy_success = wallet.execute_order(ACTIONS[0], price=100)
    previous_total = 100000
    new_total = wallet.portfolio_value({"SOL_price": 110, "ETH_price": 1000, "AAVE_price": 50})

    self.assertTrue(buy_success)
    self.assertGreater(new_total, previous_total)
    self.assertGreater(wallet.calculate_reward(previous_total, new_total), 0)

  def test_environment_state_includes_market_and_wallet(self):
    environment = Environment(sample_prices())
    wallet = Wallet(initial_budget=AGENT_CONFIG["INITIAL_STATE"].copy())
    state_key = environment.get_state_key(t=1, wallet=wallet)

    self.assertEqual(len(state_key), 7)
    self.assertIn("high_usd", state_key)
    self.assertIn("no_position", state_key)

  def test_training_updates_q_table_but_evaluation_does_not(self):
    agent = QLearningAgent(state_size=7, action_size=len(ACTIONS), q_table_filename="test.pkl")
    train_agent(agent, sample_prices(), episodes=2)
    q_table_size_after_training = len(agent.q_table)

    evaluate_agent(agent, sample_prices())

    self.assertGreater(q_table_size_after_training, 0)
    self.assertEqual(len(agent.q_table), q_table_size_after_training)

  def test_save_and_load_q_table_with_hyperparameters(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      cwd = os.getcwd()
      os.chdir(tmpdir)
      try:
        agent = QLearningAgent(state_size=1, action_size=2, q_table_filename="test.pkl")
        agent.q_table[("s",)] = np.array([1.0, 2.0])
        agent.save_q_table()

        loaded = QLearningAgent(state_size=1, action_size=2, q_table_filename="test.pkl")
        self.assertTrue(loaded.load_q_table())
        self.assertIn(("s",), loaded.q_table)
      finally:
        os.chdir(cwd)


if __name__ == "__main__":
  unittest.main()
