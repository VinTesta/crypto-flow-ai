from models.action import Action
# O valor do caixa está em USD
# As cryptos estão em unidades
AGENT_CONFIG = {
  "INITIAL_STATE": {
    "SOL": 0, 
    "ETH": 0, 
    "AAVE": 0, 
    "USD": 100000
  } # (sol, eth, aave, caixa) (0k, 0k, 0k, 100k) dol 
}

MAX_QUOTE = 5000

QL_CONFIG = {
  "LEARNING_RATE": 0.1,  # Alpha: learning rate for Q-learning updates
  "DISCOUNT_FACTOR": 0.95,  # Gamma: how much to discount future rewards
  "EXPLORATION_RATE": 1.0,  # Epsilon: initial exploration rate
  "EXPLORATION_DECAY": 0.998,  # How fast to decay epsilon (slower = more exploration)
  "MIN_EXPLORATION_RATE": 0.1,  # Minimum exploration rate (lower = more exploitation)
  "SEED": 42
}

REWARD_CONFIG = {}

ENVIROMENT_CONFIG = {
  "PAY_FEES": True,
  "TRANSACTION_FEE_RATE": 0.001
}

CRYPTO_CURRENCIES = ("SOL", "ETH", "AAVE")
CAIXA_IDX = "USD"

# As actions vão de 5 em 5 mil
ACTIONS = (
  Action(id=0, currency="SOL", side="BUY", amount=MAX_QUOTE),
  Action(id=1, currency="SOL", side="SELL", amount=MAX_QUOTE),
  Action(id=2, currency="ETH", side="BUY", amount=MAX_QUOTE),
  Action(id=3, currency="ETH", side="SELL", amount=MAX_QUOTE),
  Action(id=4, currency="AAVE", side="BUY", amount=MAX_QUOTE),
  Action(id=5, currency="AAVE", side="SELL", amount=MAX_QUOTE),
  Action(id=6)
)

SESSION_CONFIG = {
  "TRAINING_MODE": True,
  "TRAINING_EPISODE": 100,
  "RETRAIN": True,
  "TRAIN_TEST_SPLIT": 0.7
}
