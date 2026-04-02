# 🧠 Council — Multi-Agent Evolutionary Debate System

A distributed multi-agent AI system where **6 AI agents** debate, evaluate, eliminate, mutate, and evolve — using natural selection to produce the best possible answer to any question.

Built on **Ollama** for local LLM inference. Supports **distributed multi-node execution** across multiple machines for parallelized GPU workloads.

---

## How It Works

```
Question → 6 Agents generate answers (in parallel)
         → Embedding analysis (diversity & redundancy check)
         → Cross-evaluation (agents score each other)
         → Bayesian weighted voting
         → Lowest scorer eliminated ☠️
         → New mutant agent bred from top 2 🧬
         → Repeat for N generations
         → Top 2 finalists merged into FINAL ANSWER
```

---

## Project Structure — What Each File Does

| File | Purpose |
|---|---|
| `main.py` | **CLI entry point** — Rich terminal interface with interactive command loop |
| `server.py` | **Web entry point** — FastAPI + WebSocket server, serves the web UI, supports `--ngrok` for public access |
| `council.py` | **Core engine** — Orchestrates all 5 phases: generation, embedding analysis, evaluation, elimination/mutation, synthesis. Handles both single-node and distributed parallel execution |
| `config.py` | **Configuration** — Model name, Ollama URL, distributed mode toggle, node list, token limits |
| `agents.py` | **Agent definitions** — 6 default agent personas (Sage, Critic, Simplifier, Lateral, Pragmatist, Contrarian) with unique system prompts |
| `ollama_client.py` | **Ollama REST client** — Streaming and sync generation, node health checks, ngrok header support |
| `embeddings.py` | **Embedding analysis** — Cosine similarity, diversity scoring, redundancy detection, semantic clustering |
| `scoring.py` | **Bayesian scoring** — Variance-weighted evaluator aggregation, penalizes erratic/flat voters |
| `display.py` | **Rich CLI display** — Colored terminal output with spinners, tables, progress bars for each phase |
| `genome_db.py` | **Persistence** — Saves winning agent prompts and mutants to JSON for cross-session learning |
| `demo_rough.py` | **Demo/prototype** — Early rough prototype (not needed for running) |
| `web/index.html` | **Web frontend** — HTML page for the browser-based Council UI |
| `web/app.js` | **Web client** — WebSocket event handler + DOM renderer for live debate streaming |
| `web/style.css` | **Web styles** — Dark theme CSS with glassmorphism, animations, responsive layout |
| `web/favicon.svg` | **Favicon** — Brain emoji icon for the web UI |
| `requirements.txt` | **Dependencies** — rich, requests, fastapi, uvicorn, websockets, pyngrok |

---

## Setup (One-Time)

### Prerequisites

- **Python 3.10+**
- **Ollama** installed and running — [https://ollama.com](https://ollama.com)
- A pulled model (e.g. `mistral:7b-instruct-q3_K_M`)

### Install

```bash
# 1. Clone the repo
git clone https://github.com/ichhitkarwa-ui/council-CLIT.git
cd council-CLIT

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Make sure Ollama is running with your model
ollama serve                          # Terminal 1 (skip if already running as service)
ollama pull mistral:7b-instruct-q3_K_M  # One-time model download
```

### Configure Your Model

Edit `config.py` line 7 to match whatever model you pulled:

```python
MODEL_NAME = "mistral:7b-instruct-q3_K_M"   # change to your model
```

---

## Running — 3 Modes

### Mode 1: CLI (Local, Just You)

```bash
# Terminal 1
ollama serve

# Terminal 2
source venv/bin/activate
python main.py
```

**Commands:**
| Command | What |
|---|---|
| `<question>` | Ask the council (2 generations) |
| `/deep <question>` | Deep mode — 3 generations, more thorough |
| `/agents` | Show the 6 agent personas |
| `/history` | Show genome database (past winners) |
| `/quit` | Exit |

---

### Mode 2: Web + ngrok (Public Access — Anyone Can Use It)

This lets anyone access your Council through a public URL. **Your GPU does all the work**, they just type in a browser.

#### One-time ngrok setup:

1. Sign up at [https://dashboard.ngrok.com/signup](https://dashboard.ngrok.com/signup) (free)
2. Get your auth token from [https://dashboard.ngrok.com/get-started/your-authtoken](https://dashboard.ngrok.com/get-started/your-authtoken)
3. Run:
```bash
source venv/bin/activate
python -c "from pyngrok import ngrok; ngrok.set_auth_token('YOUR_TOKEN_HERE')"
```

#### Every time you want to host:

```bash
# Terminal 1
ollama serve

# Terminal 2
source venv/bin/activate
python server.py --ngrok
```

Output will show:
```
🧠 Council Web Server starting...
📡 Local:  http://localhost:8000
🌐 Public: https://abc123.ngrok-free.app

📋 Share this URL with friends: https://abc123.ngrok-free.app
```

Share that `https://...ngrok-free.app` URL → anyone opens it in a browser → types a question → watches the full debate live.

> **Without `--ngrok`:** Run `python server.py` for local-only access at `http://localhost:8000`

---

### Mode 3: Distributed System (Multiple GPUs, Same Network)

Split the workload across multiple machines on the same WiFi/hotspot. Instead of your one GPU running all 6 agents sequentially, agents run **in parallel** across multiple GPUs.

```
┌─────────────────────────┐
│  YOUR MACHINE            │
│  Council (coordinator)   │
│  + 3 agents on your GPU  │
└──────┬──────────────────┘
       │ HTTP (same WiFi)
┌──────▼──────────────────┐
│  FRIEND'S MACHINE        │
│  Ollama only             │
│  + 3 agents on their GPU │
└─────────────────────────┘
```

#### What YOUR FRIEND does (on their laptop):

```bash
# 1. Install Ollama (one-time)
curl -fsSL https://ollama.com/install.sh | sh

# 2. Pull a model (one-time)
ollama pull mistral:latest

# 3. Start Ollama, listening on all interfaces (every time)
OLLAMA_HOST=0.0.0.0 ollama serve

# 4. Find their IP and tell you
hostname -I | awk '{print $1}'
# Example output: 192.168.1.10
```

> **⚠️ `OLLAMA_HOST=0.0.0.0` is important!** Without it, Ollama only accepts connections from their own machine. This flag makes it accept connections from YOUR machine over the network.

**Friend is done. No code, no Python, no venv needed. Just Ollama running.**

#### What YOU do (on your laptop):

**Step 1:** Edit `config.py`:

```python
# Change this:
DISTRIBUTED = False
# To this:
DISTRIBUTED = True

# Add your friend's IP to the node list:
OLLAMA_NODES = [
    {"url": "http://localhost:11434",         "name": "my-pc"},
    {"url": "http://192.168.1.10:11434",      "name": "friend-pc", "model": "mistral:latest"},
]
```

> Replace `192.168.1.10` with your friend's actual IP. If their model name is different from yours, specify it in the `"model"` field.

**Step 2:** Run Council:

```bash
# Terminal 1
ollama serve

# Terminal 2
source venv/bin/activate
python main.py            # CLI mode
# OR
python server.py --ngrok  # Web mode with public access
```

You'll see agents dispatched across both machines:
```
🌐 Distributed mode — checking node health...
  Node [my-pc] http://localhost:11434 — ✅ ONLINE
  Node [friend-pc] http://192.168.1.10:11434 — ✅ ONLINE
🟢 Cluster ready: 2 node(s) active

  📡 🧙 Sage → [my-pc]
  📡 🔍 Critic → [friend-pc]
  📡 ✨ Simplifier → [my-pc]
  📡 🌀 Lateral → [friend-pc]
  ...
⏳ Generating 6 responses in parallel across 2 node(s)...
```

#### Adding More Friends

Each new friend does the same 4 steps above. You just add one line to `OLLAMA_NODES`:

```python
OLLAMA_NODES = [
    {"url": "http://localhost:11434",         "name": "my-pc"},
    {"url": "http://192.168.1.10:11434",      "name": "friend1-pc", "model": "mistral:latest"},
    {"url": "http://192.168.1.15:11434",      "name": "friend2-pc", "model": "phi3:mini"},
    {"url": "http://192.168.1.20:11434",      "name": "friend3-pc", "model": "llama3:8b"},
]
```

**Performance scaling:**

| Nodes | Agents Per GPU | Approx Speed |
|---|---|---|
| 1 (just you) | 6 | ~7-8 min |
| 2 (you + 1 friend) | 3 each | ~4 min |
| 3 (you + 2 friends) | 2 each | ~2.5 min |
| 6 (you + 5 friends) | 1 each | ~1.5 min |

---

## Architecture

```
main.py / server.py          ← Entry points (CLI or Web)
        │
        ▼
    council.py               ← Core orchestration engine
        │
   ┌────┼────┬──────────┐
   │    │    │          │
   ▼    ▼    ▼          ▼
agents  ollama_client  embeddings  scoring
 .py      .py           .py        .py
   │         │
   │         ▼
   │    Ollama REST API
   │    (local or distributed nodes)
   │
   ▼
display.py  ← Rich terminal output
genome_db.py ← Persistence (winning prompts)
```

---

## Tech Stack

- **LLM Backend:** Ollama (local inference)
- **CLI:** Rich (colored terminal, tables, spinners)
- **Web Server:** FastAPI + WebSocket (real-time streaming)
- **Web Frontend:** Vanilla HTML/CSS/JS (dark theme, glassmorphism)
- **Distributed:** ThreadPoolExecutor + round-robin node dispatch
- **Public Access:** pyngrok (ngrok tunnel from Python)

---

## License

MIT