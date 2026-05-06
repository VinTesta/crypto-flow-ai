import os
from config import QL_CONFIG, ACTIONS
import numpy as np
import pickle
import random
from collections import defaultdict

class QLearningAgent:
  def __init__(self, state_size, action_size, q_table_filename):

    self.q_table = defaultdict(self._default_q_values)  # Initialize Q-table with default values for unseen states
    self.q_table_path = os.path.join("q_learning", "q_tables", q_table_filename)

    self.state_size = state_size
    self.action_size = action_size

    self.learning_rate = QL_CONFIG["LEARNING_RATE"]  # Alpha
    self.discount_factor = QL_CONFIG["DISCOUNT_FACTOR"]  # Gamma
    self.exploration_rate = QL_CONFIG["EXPLORATION_RATE"]  # Epsilon
    self.exploration_decay = QL_CONFIG["EXPLORATION_DECAY"]  # Epsilon decay
    self.min_exploration_rate = QL_CONFIG["MIN_EXPLORATION_RATE"]  # Minimum epsilon
    self.seed = QL_CONFIG.get("SEED")

    if self.seed is not None:
      random.seed(self.seed)
      np.random.seed(self.seed)

  def _default_q_values(self):
    """Return a zero-initialized vector for the Q-table."""
    return np.zeros(self.action_size)

  def get_action(self, state, use_epsilon=True):
    """
    Get an action based on the current state using epsilon-greedy strategy.
    
    Args:
        state: The current state tuple.
        use_epsilon (bool): Whether to use epsilon-greedy exploration. 
          If False, always choose the best action.
    
    Returns:
        int: The chosen action index.
    """
    if len(state) != self.state_size:
      print(f"Warning: State has {len(state)} variables, but state_size is {self.state_size}")
    
    # Caso esteja no modo de treinamento onde ele deve explorar mais
    # Ele gera um valor random e valida se está dentro do range de explorar
    # Se sim ele aleatóriamente seleciona uma ação randomica
    if use_epsilon and random.uniform(0, 1) < self.exploration_rate:
      return random.randint(0, self.action_size - 1)
    
    # Se não ele busca a melhor ação para aquele estado
    else:
      if state not in self.q_table:
        return self.action_size - 1

      return np.argmax(self.q_table[state])
    
  def update_q_value(self, state, action, reward, next_state, done=False):
    if done:
      td_target = reward
    else:
      best_next_action = np.argmax(self.q_table[next_state])
      td_target = reward + self.discount_factor * self.q_table[next_state][best_next_action]

    td_error = td_target - self.q_table[state][action]
    self.q_table[state][action] += self.learning_rate * td_error

  def decay_exploration(self):
    """Gradually decay the exploration rate (epsilon)."""
    self.exploration_rate = max(self.min_exploration_rate, self.exploration_rate * self.exploration_decay)

  def load_q_table(self):
    """Load the Q-table from a file. Returns True if successful, False if the file does not exist."""
    try:
      with open(self.q_table_path, "rb") as f:
        loaded_data = pickle.load(f)
        loaded_table = loaded_data.get("q_table") if isinstance(loaded_data, dict) and "q_table" in loaded_data else loaded_data

        if isinstance(loaded_table, dict):
          self.q_table = defaultdict(self._default_q_values, loaded_table)
        else:
          self.q_table = loaded_table
        return True
    except FileNotFoundError:
      return False
    except (EOFError, pickle.UnpicklingError):
      # File exists but is corrupted or empty - delete it and start fresh
      print(f"Warning: Corrupted Q-table file detected. Deleting and starting fresh.")
      os.remove(self.q_table_path)
      return False
    
  
    
  def save_q_table(self):
    """Save the Q-table to a file."""
    os.makedirs(os.path.dirname(self.q_table_path), exist_ok=True)
    payload = {
      "q_table": dict(self.q_table),
      "hyperparameters": self.get_hyperparameters(),
      "state_size": self.state_size,
      "action_size": self.action_size
    }

    with open(self.q_table_path, "wb") as f:
      pickle.dump(payload, f)

  def print_q_table(self):
    for state, q_values in self.q_table.items():
      best_action_index = int(np.argmax(q_values))
      best_action = ACTIONS[best_action_index]
      print("STATE:", state)
      print("BEST ACTION:", f"{best_action.side} {best_action.currency}")
      print("MAX Q-VALUE:", q_values[best_action_index])
      print()
    
  def get_exploration_rate(self):
    """Get the current exploration rate."""
    return self.exploration_rate

  def get_hyperparameters(self):
    return {
      "learning_rate": self.learning_rate,
      "discount_factor": self.discount_factor,
      "exploration_rate": self.exploration_rate,
      "exploration_decay": self.exploration_decay,
      "min_exploration_rate": self.min_exploration_rate,
      "seed": self.seed
    }
