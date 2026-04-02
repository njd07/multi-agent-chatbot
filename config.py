"""Council system configuration constants."""

# ============================================================
# Ollama — Single-node mode (default)
# ============================================================
OLLAMA_URL = "http://localhost:11434"
MODEL_NAME = "mistral:7b-instruct-q3_K_M"

# ============================================================
# Distributed mode — set DISTRIBUTED = True and add nodes
# ============================================================
# Set to True to enable multi-node distributed generation.
# When False, all agents run against OLLAMA_URL above.
DISTRIBUTED = False

# Each node is a dict with:
#   - url:   The Ollama REST API base URL (e.g. http://192.168.1.5:11434)
#   - name:  A friendly label for logging
#   - model: (optional) Override MODEL_NAME for this node. If omitted, uses MODEL_NAME.
#
# Example with two friends on same WiFi:
#   OLLAMA_NODES = [
#       {"url": "http://localhost:11434",      "name": "my-pc"},
#       {"url": "http://192.168.1.10:11434",   "name": "friend-aman", "model": "mistral:latest"},
#       {"url": "http://192.168.1.15:11434",   "name": "friend-ravi", "model": "phi3:mini"},
#   ]
OLLAMA_NODES = [
    {"url": "http://localhost:11434", "name": "local"},
]

# Token limits
MAX_TOKENS_GENERATION = 300
MAX_TOKENS_EVALUATION = 250
MAX_TOKENS_MUTATION = 200
MAX_TOKENS_SYNTHESIS = 500

# Council
DEFAULT_AGENT_COUNT = 6
DEFAULT_GENERATIONS = 2
DEEP_GENERATIONS = 3

# Persistence
GENOME_DB_PATH = "~/.council/genome.json"
