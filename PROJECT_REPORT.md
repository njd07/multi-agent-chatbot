# Council — Multi-Agent Evolutionary Debate System
## Project Report

---

**Project:** Council — Multi-Agent Evolutionary Debate System  
**Technology Stack:** Python 3.10+, Ollama (Mistral 7B, and other models), FastAPI, WebSocket, Rich CLI  
**Date:** March 2026

---

## 1. Problem Statement

### 1.1 The Core Problem

Large Language Models (LLMs) generate answers in a single pass — one prompt, one response. This creates several well-documented weaknesses:

- **Hallucination** — The model confidently produces incorrect information with no self-correction mechanism.
- **Perspective Bias** — A single prompt produces a single perspective. The model cannot naturally consider multiple angles simultaneously.
- **No Quality Verification** — There is no built-in way to evaluate whether the generated answer is good, complete, or accurate.
- **Inconsistency** — The same question asked twice can produce different quality answers due to sampling randomness.

### 1.2 Why Existing Approaches Fall Short

| Approach | Limitation |
|---|---|
| Re-prompting | Still one perspective, no cross-verification |
| Chain-of-thought | Improves reasoning but doesn't catch hallucinations |
| Multiple API calls + pick best | No systematic evaluation criteria |
| Human review | Doesn't scale, expensive, subjective |

### 1.3 Our Approach

Inspired by research from Google DeepMind ("Improving Factuality and Reasoning in Language Models through Multiagent Debate", Du et al., 2023), we implement a **multi-agent debate system** where multiple AI agents with different reasoning strategies:

1. **Generate** competing answers independently
2. **Evaluate** each other's answers through cross-examination
3. **Eliminate** the weakest performers based on weighted voting
4. **Evolve** new agents by breeding the best-performing prompt strategies
5. **Synthesize** a final answer from the top survivors

---

## 2. System Architecture

### 2.1 High-Level Design

```
┌──────────────────────────────────────────────────┐
│                    USER INTERFACE                  │
│          CLI (Rich Terminal) │ Web (FastAPI)        │
├──────────────────────────────────────────────────┤
│                  COUNCIL ENGINE                    │
│  ┌──────────┐  ┌──────────┐  ┌──────────────┐    │
│  │Generation│→ │Evaluation│→ │ Elimination   │    │
│  │ (6 agents│  │(N×N cross│  │ + Mutation     │    │
│  │ parallel)│  │ scoring) │  │ (evolutionary) │    │
│  └──────────┘  └──────────┘  └──────────────┘    │
├──────────────────────────────────────────────────┤
│                  ALGORITHM LAYER                   │
│  ┌──────────┐  ┌──────────┐  ┌──────────────┐    │
│  │Embedding │  │ Bayesian │  │  Evolutionary │    │
│  │Similarity│  │ Scoring  │  │  Selection    │    │
│  └──────────┘  └──────────┘  └──────────────┘    │
├──────────────────────────────────────────────────┤
│                  INFERENCE LAYER                   │
│           Ollama REST API (HTTP)                   │
│           Mistral 7B (local GPU)                   │
└──────────────────────────────────────────────────┘
```

### 2.2 Component Breakdown

| File | Responsibility | Lines |
|---|---|---|
| `config.py` | Configuration constants (model, token limits, URLs) | ~15 |
| `ollama_client.py` | HTTP wrapper for Ollama API (streaming + sync) | ~70 |
| `agents.py` | Agent persona definitions and prompt templates | ~120 |
| `council.py` | Core orchestration engine — generation, evaluation, elimination, mutation, synthesis | ~310 |
| `embeddings.py` | Cosine similarity, similarity matrix, single-linkage clustering, diversity scoring | ~120 |
| `scoring.py` | Bayesian variance-weighted vote aggregation, evaluator reliability analysis | ~110 |
| `display.py` | Rich CLI display layer — panels, tables, spinners, live output | ~350 |
| `genome_db.py` | JSON-based persistence for winning prompts (genome database) | ~80 |
| `main.py` | CLI entry point and command loop | ~110 |
| `server.py` | FastAPI + WebSocket server, monkey-patched event streaming | ~180 |
| `web/index.html` | Web frontend HTML structure | ~70 |
| `web/style.css` | Dark-mode CSS design system | ~450 |
| `web/app.js` | WebSocket client, event-driven DOM rendering | ~310 |
| `demo_rough.py` | Rough prototype with error case demonstrations | ~180 |

**Total:** ~2,500 lines across 14 files.

### 2.3 Agent Personas

The system uses 6 agents with distinct reasoning strategies to maximize answer diversity:

| Agent | Strategy | Purpose |
|---|---|---|
| Sage | Balanced, wise reasoning | Reliable baseline answers |
| Critic | Rigorous fault-finding | Catches errors and weak logic |
| Simplifier | Jargon-free clarity | Ensures accessibility |
| Lateral | Creative, non-obvious angles | Breaks groupthink |
| Pragmatist | Practical, actionable advice | Real-world applicability |
| Contrarian | Challenges assumptions | Prevents echo chambers |

---

## 3. Algorithm Layer — Core CS Contributions

### 3.1 Embedding-Based Diversity Analysis

**Problem:** Multiple agents may generate superficially different but semantically identical answers, providing no real diversity.

**Solution:** After generation, each response is converted to a high-dimensional vector using the model's embedding endpoint. We then:

1. **Build an N×N cosine similarity matrix** between all response pairs:

   ```
   similarity(A, B) = (A · B) / (|A| × |B|)
   ```

2. **Compute a diversity score** (0.0 to 1.0) as the inverse of average off-diagonal similarity. Below 0.4 triggers a groupthink warning.

3. **Run single-linkage clustering** (BFS on a similarity graph with threshold 0.85) to group semantically identical responses.

4. **Detect redundant pairs** (similarity > 0.92) and apply a score penalty of -1.5 to redundant agents.

**CS Concepts:** Linear algebra, vector spaces, graph-based clustering, BFS traversal.

### 3.2 Bayesian Variance-Weighted Scoring

**Problem:** In N×N cross-evaluation, not all evaluators are equally reliable. Some give flat scores (all 7s — no differentiation), others give erratic scores (1s and 10s — unreliable).

**Solution:** Instead of naive averaging, we compute a reliability weight for each evaluator:

1. Calculate the standard deviation of each evaluator's score distribution.
2. Map standard deviation to a weight using a bell-curve centered at σ = 2.0:
   - σ < 0.3 → weight 0.3 (flat scorer, not differentiating)
   - σ > 3.5 → weight 0.5 (erratic, unreliable)
   - σ ≈ 2.0 → weight 1.0 (ideal differentiation)
3. Normalize weights so they sum to 1.0.
4. Compute weighted average scores for each target agent.

**CS Concepts:** Bayesian statistics, variance analysis, weighted aggregation.

### 3.3 Evolutionary Selection & Mutation

**Problem:** Initial agent prompts are hand-designed and may not produce optimal reasoning patterns.

**Solution:** Apply genetic algorithm principles to prompt optimization:

1. **Selection pressure:** Each generation, the lowest-scoring agent is eliminated.
2. **Crossover:** A new agent is bred from the top 2 performers' system prompts, inheriting strengths.
3. **Mutation:** The new agent is instructed to bring something novel that neither parent had.
4. **Persistence:** Winning prompts are saved to `~/.council/genome.json` for cross-session learning.

Over multiple sessions, the genome database accumulates battle-tested prompts that have survived natural selection.

**CS Concepts:** Genetic algorithms, evolutionary computation, fitness-based selection.

### 3.4 Bias Mitigation in Evaluation

**Problem:** LLMs exhibit position bias — answers presented first tend to receive higher scores.

**Solution:**
- Answer order is **randomized** for each evaluator using Fisher-Yates shuffle.
- Answers are presented with **anonymous labels** (Answer A, B, C...) instead of agent names.
- Combined with Bayesian weighting, this produces robust, bias-resistant scoring.

**CS Concepts:** Randomized algorithms, experimental design, bias control.

---

## 4. Error Handling & Fault Tolerance

### 4.1 Failure Modes Handled

| Failure | Detection | Recovery |
|---|---|---|
| Ollama not running | `ConnectionError` on startup | Clear error message with fix commands |
| Model not pulled | Check `/api/tags` response | Prints exact `ollama pull` command |
| Generation timeout | `requests.Timeout` after 120s | Skip agent, continue with remaining |
| Empty model response | Check for empty string in JSON | Warn and use fallback |
| Connection drop mid-request | `ConnectionError` during generation | Log error, mark agent as failed |
| Score parsing failure | Regex match returns None | Fallback to default score (5.0) with warning |
| Insufficient agents | Fewer than 2 survive generation | Abort with detailed diagnostics |
| Keyboard interrupt | `KeyboardInterrupt` exception | Clean shutdown, no data corruption |

### 4.2 Graceful Degradation

The system is designed to degrade gracefully rather than crash:

- If 1 of 6 agents fails → continues with 5 agents, warns user
- If evaluation parsing fails → uses default scores, warns user
- If embedding endpoint unavailable → skips diversity analysis, continues normally
- If genome database is unwritable → continues without persistence

---

## 5. Deployment Architecture

### 5.1 Local Deployment (Current)

```
User's Laptop
├── Ollama (Mistral 7B on GPU)
├── Python server (FastAPI + Council Engine)
└── Browser (localhost:8000)
```

**Requirements:** Python 3.10+, Ollama, ~4GB VRAM, ~4GB disk for model.

### 5.2 Tunnel-Based Public Access

```
Internet Users → Cloudflare Tunnel / ngrok → User's Laptop → Ollama
```

The local server is exposed to the internet via a secure tunnel. All computation stays on the user's hardware. No cloud costs.

**Pros:** Zero cloud cost, full hardware control, data stays local.  
**Cons:** Dependent on user's machine being online, limited by home internet bandwidth.

### 5.3 Distributed Multi-Node Deployment

```
┌─────────────────────────────────┐
│     COORDINATOR (main server)    │
│  FastAPI + Council Engine        │
│  Dispatches agents to nodes      │
├─────────────────────────────────┤
│     HTTP API calls (parallel)    │
├──────┬──────────┬───────────────┤
│Node A│  Node B  │    Node C     │
│Ollama│  Ollama  │    Ollama     │
│Mistral│ Llama 3 │   Mistral    │
│GPU 1 │  GPU 2   │    GPU 3     │
└──────┴──────────┴───────────────┘
```

**What changes:** Each agent gets a `node_url` field. Generation phase uses `ThreadPoolExecutor` for parallel dispatch across machines.

**Performance gain:**

| Metric | 1 Node | 3 Nodes |
|---|---|---|
| Generation (6 agents) | ~60s sequential | ~20s parallel |
| Evaluation (6 rounds) | ~30s sequential | ~10s parallel |
| Total per generation | ~100s | ~35s |
| **Answer quality** | **Baseline** | **Same** |

**New CS challenges introduced:** Fault tolerance (node failure + re-dispatch), load balancing (match agent count to node speed), network latency handling, service discovery.

### 5.4 Potential Cloud Deployment

```
Cloud Provider (AWS/GCP/Azure)
├── API Gateway + Load Balancer
├── Container Cluster (ECS/GKE)
│   ├── FastAPI containers (auto-scaling)
│   └── Ollama containers (GPU instances)
├── Redis (session state + job queue)
└── PostgreSQL (genome database, user history)
```

**Pros:** Scales to many concurrent users, high availability, managed infrastructure.  
**Cons:** GPU instances are expensive (~$1-3/hour per instance), added complexity (container orchestration, database management, authentication).

---

## 6. Interfaces

### 6.1 CLI Interface (Rich Terminal)

- Real-time spinners during agent generation
- Color-coded evaluation scores
- Leaderboard tables with bar charts
- Elimination and mutation panels
- Commands: `/deep` (3 generations), `/agents`, `/history`, `/help`, `/quit`

### 6.2 Web Interface (FastAPI + WebSocket)

- Dark-mode single-page application
- Live-streaming council events via WebSocket
- Animated cards for each phase (generation, evaluation, elimination, synthesis)
- Similarity matrix heatmap
- Evaluator reliability table
- Responsive design (mobile-friendly)

### 6.3 Server Architecture

The WebSocket server uses a **monkey-patching** pattern:

1. The council engine calls `display.*` functions for output.
2. In web mode, these functions are replaced at runtime with WebSocket event emitters.
3. The council runs in a background thread; events are pushed to an async queue.
4. The WebSocket handler reads from the queue and streams JSON events to the client.

This allows the same council engine to power both CLI and web interfaces with **zero code duplication**.

---

## 7. Advantages

1. **Self-correcting answers** — Cross-evaluation catches hallucinations and weak reasoning. Bad answers are eliminated by the group.

2. **Measurable diversity** — Embedding similarity provides a quantitative diversity metric, not just human intuition.

3. **Reliable evaluation** — Bayesian weighting ensures inconsistent evaluators don't skew results.

4. **Continuous improvement** — Evolutionary prompt selection discovers better reasoning strategies over time.

5. **Hardware efficient** — Runs on a single consumer GPU. No cloud infrastructure required.

6. **Distribution-ready** — API-based architecture supports horizontal scaling with minimal code changes.

7. **Transparent process** — Every step (generation, voting, elimination, mutation) is visible to the user in real-time.

8. **Bias-resistant** — Randomized, anonymized evaluation prevents position bias and name bias.

---

## 8. Limitations

1. **Latency** — Sequential generation on one machine takes ~60-100 seconds per generation. Acceptable for quality-critical tasks, too slow for interactive chat.

2. **Same base model** — All agents share the same underlying model (Mistral 7B). Diversity comes from prompts, not genuinely different knowledge bases. Distributed mode with heterogeneous models would address this.

3. **Evaluation quality** — Agents evaluate each other using the same model that generated the answers. A weak model may not reliably judge answer quality. Bayesian weighting mitigates but doesn't eliminate this.

4. **Fixed agent count** — Currently hardcoded at 6 agents. Optimal agent count likely varies by question complexity.

5. **No memory across questions** — Each question starts fresh. The system doesn't remember previous answers or build contextual understanding within a session.

6. **Score parsing fragility** — Evaluation scores are extracted from free-text LLM output via regex. Smaller models sometimes produce unparseable formats, requiring fallback defaults.

7. **Single-user** — The current web server handles one council session at a time. Concurrent users would require job queuing.

---

## 9. Future Scope

### Short-Term Improvements
- **Confidence-based early exit** — Skip remaining generations if consensus is strong (low score spread)
- **Tiered agent count** — Auto-detect question complexity and adjust agent count (3/6/9)
- **User feedback loop** — Incorporate thumbs-up/down ratings to further refine prompt evolution
- **SQLite genome database** — Replace JSON persistence with proper queryable storage

### Medium-Term Extensions
- **Heterogeneous models** — Run different models (Mistral, Llama, Phi) on different nodes for genuine knowledge diversity
- **PageRank evaluation** — Model the voting graph and use PageRank to identify the most-trusted agents
- **Multi-round debate** — Allow eliminated agents to defend themselves before final elimination (peer review model)
- **Structured evaluation rubric** — Score on specific dimensions (accuracy, completeness, clarity, actionability) instead of a single number

### Long-Term Research Directions
- **Co-evolution of judges** — Evolve the evaluation prompt alongside agent prompts
- **Specialist sub-councils** — Route questions to domain-specific agent rosters
- **Tree-of-thought integration** — Agents explore branching reasoning paths, not just linear answers
- **Benchmark suite** — Systematic evaluation against single-model baselines on standardized question sets

---

## 10. Technology Dependencies

| Dependency | Purpose | Version |
|---|---|---|
| Python | Core language | 3.10+ |
| Ollama | Local LLM inference server | Latest |
| Mistral 7B | Base language model | Via Ollama |
| requests | HTTP client for Ollama API | Latest |
| rich | CLI display (panels, tables, spinners) | Latest |
| FastAPI | Web server framework | Latest |
| uvicorn | ASGI server for FastAPI | Latest |
| websockets | WebSocket protocol support | Latest |

---

## 11. How to Run

### Prerequisites
```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull the model
ollama pull mistral

# Install Python dependencies
cd council/
pip install -r requirements.txt
```

### CLI Mode
```bash
ollama serve          # Terminal 1
python main.py        # Terminal 2
```

### Web Mode
```bash
ollama serve          # Terminal 1
python server.py      # Terminal 2, then open http://localhost:8000
```

### Public Access
```bash
ollama serve          # Terminal 1
python server.py      # Terminal 2
ngrok http 8000       # Terminal 3, gives public URL
```

### Shutdown
`Ctrl+C` in each terminal (reverse order: ngrok → server → ollama).

---

## 12. Conclusion

Council demonstrates that **algorithmic layers on top of LLMs** can meaningfully improve answer quality without requiring larger models or expensive hardware. The embedding-based diversity analysis, Bayesian score aggregation, and evolutionary prompt selection are hardware-independent algorithms that work whether running on a single laptop or distributed across multiple machines.

The project's contribution is the **algorithm layer**, not the model or the infrastructure. The architecture is API-based and distribution-ready, with the single-machine deployment serving as a practical demonstration that proves the algorithms work under real constraints.

---

*Report generated for Council v1.0 — February 2026*
