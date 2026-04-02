"""Core council engine — orchestrates the full evolutionary debate loop.

Supports both single-node and distributed multi-node execution.
In distributed mode, ALL phases (generation, evaluation, elimination, mutation)
are dispatched across OLLAMA_NODES in parallel using ThreadPoolExecutor.
"""

import re
import time
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from agents import Agent, get_default_agents, create_mutant_agent
from ollama_client import generate_stream, generate_sync, get_available_nodes
from genome_db import save_winner, save_mutant
from embeddings import (
    get_embedding,
    build_similarity_matrix,
    find_redundant_pairs,
    cluster_responses,
    compute_diversity_score,
)
from scoring import compute_evaluator_weights, weighted_aggregate, get_evaluator_report
from config import (
    DISTRIBUTED,
    OLLAMA_NODES,
    OLLAMA_URL,
    MODEL_NAME,
    MAX_TOKENS_GENERATION,
    MAX_TOKENS_EVALUATION,
    MAX_TOKENS_MUTATION,
    MAX_TOKENS_SYNTHESIS,
)
import display


class Council:
    """Orchestrates multi-agent generation, evaluation, elimination, and evolution."""

    def __init__(self):
        self.agents: list[Agent] = get_default_agents()
        self.total_calls: int = 0
        self.eliminated_names: list[str] = []
        self.active_nodes: list[dict] = []  # populated in distributed mode

    def _get_node_for_agent(self, index: int) -> dict | None:
        """Get the node assignment for a given agent index (round-robin)."""
        if not DISTRIBUTED or not self.active_nodes:
            return None
        return self.active_nodes[index % len(self.active_nodes)]

    def _get_any_node(self) -> tuple[str | None, str | None]:
        """Get any available node's url and model for single-shot tasks."""
        if not DISTRIBUTED or not self.active_nodes:
            return None, None
        node = random.choice(self.active_nodes)
        return node["url"], node["model"]

    def run(self, question: str, generations: int = 2):
        """Run the full council process for a question."""
        start_time = time.time()

        # --- Check cluster health in distributed mode ---
        if DISTRIBUTED:
            self._check_cluster()

        for gen in range(1, generations + 1):
            alive_agents = [a for a in self.agents if a.alive]

            # --- PHASE 1: GENERATION ---
            display.phase_header(1, "GENERATION", gen, generations)

            if DISTRIBUTED and self.active_nodes:
                self._generate_distributed(question, alive_agents)
            else:
                self._generate_all(question, alive_agents)

            # Show response summaries
            summaries = [
                (a.emoji, a.name, a.response) for a in alive_agents
            ]
            display.show_all_responses(summaries)

            # --- PHASE 1.5: EMBEDDING ANALYSIS ---
            display.phase_header("∿", "EMBEDDING ANALYSIS", gen, generations)
            self._embedding_analysis(alive_agents)

            # --- PHASE 2: CROSS-EVALUATION ---
            display.phase_header(2, "CROSS-EVALUATION", gen, generations)

            if DISTRIBUTED and self.active_nodes:
                self._evaluate_distributed(question, alive_agents)
            else:
                self._evaluate_all(question, alive_agents)

            # --- PHASE 3: TALLY & ELIMINATE ---
            display.phase_header(3, "ELIMINATION", gen, generations)
            standings = self._get_standings(alive_agents)
            display.show_standings(standings, highlight_last=True)

            eliminated = self._eliminate_lowest(alive_agents)
            if eliminated:
                self.eliminated_names.append(eliminated.name)

            # --- PHASE 4: MUTATION --- (skip on last generation)
            if gen < generations:
                display.phase_header(4, "MUTATION", gen, generations)
                self._mutate(eliminated, alive_agents, question)

        # --- PHASE 5: SYNTHESIS ---
        display.show_synthesis_start()
        alive_agents = [a for a in self.agents if a.alive]
        top2 = sorted(alive_agents, key=lambda a: a.avg_score, reverse=True)[:2]
        final_answer = self._synthesize(question, top2)

        elapsed = time.time() - start_time

        stats = {
            "generations": generations,
            "total_calls": self.total_calls,
            "elapsed": elapsed,
            "eliminated": self.eliminated_names,
        }
        display.show_final_answer(
            final_answer,
            f"{top2[0].emoji} {top2[0].name}",
            f"{top2[1].emoji} {top2[1].name}",
            stats,
        )

        # Save winner to genome DB
        winner = top2[0]
        save_winner(winner.name, winner.system_prompt, winner.avg_score, question)

        return final_answer

    def _check_cluster(self):
        """Validate distributed cluster nodes on startup."""
        display.show_info("🌐 Distributed mode — checking node health...")
        node_health = get_available_nodes()

        self.active_nodes = []
        for h in node_health:
            status = "✅ ONLINE" if h["online"] else "❌ OFFLINE"
            models = ", ".join(h.get("models", [])) if h["online"] else h.get("error", "")
            display.show_info(f"  Node [{h['name']}] {h['url']} — {status} — Models: {models}")
            if h["online"]:
                # Find the node config to get its model override
                node_config = next(
                    (n for n in OLLAMA_NODES if n["url"] == h["url"]), {}
                )
                self.active_nodes.append({
                    "url": h["url"],
                    "name": h["name"],
                    "model": node_config.get("model", MODEL_NAME),
                })

        if not self.active_nodes:
            display.show_error("No healthy nodes found! Falling back to local Ollama.")
            self.active_nodes = []  # will use single-node fallback
        else:
            display.show_info(
                f"🟢 Cluster ready: {len(self.active_nodes)} node(s) active"
            )

    # ==================================================================
    # PHASE 1: GENERATION
    # ==================================================================

    def _generate_all(self, question: str, agents: list[Agent]):
        """Generate responses from all alive agents, sequentially with streaming."""
        for agent in agents:
            display.agent_generating_start(agent.name, agent.emoji)

            response_parts = []
            token_count = 0
            for token in generate_stream(
                agent.system_prompt, question, MAX_TOKENS_GENERATION
            ):
                response_parts.append(token)
                token_count += 1
                # Update display periodically
                if token_count % 8 == 0:
                    display.agent_generating_stream_line(
                        agent.name, agent.emoji, "".join(response_parts)
                    )

            agent.response = "".join(response_parts).strip()
            display.agent_generating_done(agent.name, agent.emoji, agent.response)
            self.total_calls += 1

    def _generate_distributed(self, question: str, agents: list[Agent]):
        """
        Generate responses in parallel across distributed nodes.
        Agents are assigned round-robin to available nodes.
        """
        nodes = self.active_nodes

        # Assign agents to nodes (round-robin)
        assignments = []
        for i, agent in enumerate(agents):
            node = nodes[i % len(nodes)]
            assignments.append((agent, node))
            display.show_info(
                f"  📡 {agent.emoji} {agent.name} → [{node['name']}]"
            )

        # Show a SINGLE status line (not individual spinners!)
        display.show_info(f"⏳ Generating {len(agents)} responses in parallel across {len(nodes)} node(s)...")

        def generate_on_node(agent: Agent, node: dict) -> tuple[Agent, str]:
            """Generate a response for one agent on one node."""
            response = generate_sync(
                agent.system_prompt,
                question,
                MAX_TOKENS_GENERATION,
                node_url=node["url"],
                node_model=node["model"],
            )
            return agent, response

        # Execute in parallel
        with ThreadPoolExecutor(max_workers=len(nodes)) as executor:
            futures = {
                executor.submit(generate_on_node, agent, node): agent
                for agent, node in assignments
            }

            for future in as_completed(futures):
                try:
                    agent, response = future.result()
                    agent.response = response.strip()
                    # Show completed (no spinner — just a done message)
                    display.agent_generating_done(agent.name, agent.emoji, agent.response)
                    self.total_calls += 1
                except Exception as e:
                    agent = futures[future]
                    display.show_error(
                        f"{agent.emoji} {agent.name} generation failed: {e}"
                    )
                    agent.response = "[Generation failed on remote node]"
                    self.total_calls += 1

    # ==================================================================
    # PHASE 1.5: EMBEDDING ANALYSIS
    # ==================================================================

    def _embedding_analysis(self, agents: list[Agent]):
        """
        Compute embeddings for all responses, check diversity,
        and deduplicate near-identical answers.
        """
        display.show_info("Computing response embeddings...")

        # Get embeddings (use first available node for embedding computation)
        embed_url = None
        embed_model = None
        if DISTRIBUTED and self.active_nodes:
            embed_url = self.active_nodes[0]["url"]
            embed_model = self.active_nodes[0]["model"]

        names = [a.name for a in agents]
        embeddings = []
        for agent in agents:
            try:
                emb = get_embedding(agent.response, node_url=embed_url, node_model=embed_model)
                embeddings.append(emb)
            except Exception:
                # If embedding fails, use empty vector (won't match anything)
                embeddings.append([0.0] * 10)

        if not embeddings or not embeddings[0]:
            display.show_info("Embedding analysis skipped (model may not support embeddings)")
            return

        # Build similarity matrix
        matrix = build_similarity_matrix(embeddings)

        # Diversity score
        diversity = compute_diversity_score(matrix)
        display.show_diversity_score(diversity)

        # Show similarity heatmap
        display.show_similarity_matrix(names, matrix)

        # Find redundant pairs
        redundant = find_redundant_pairs(names, matrix, threshold=0.92)
        if redundant:
            display.show_redundant_pairs(redundant)

        # Cluster responses
        clusters = cluster_responses(names, matrix, threshold=0.85)
        if any(len(c) > 1 for c in clusters):
            display.show_clusters(clusters)

            # Auto-kill redundant agents (keep the first in each cluster)
            for cluster in clusters:
                if len(cluster) > 1:
                    for redundant_name in cluster[1:]:
                        for agent in agents:
                            if agent.name == redundant_name:
                                display.show_info(
                                    f"⚠️  {agent.emoji} {agent.name} flagged as "
                                    f"redundant (too similar to {cluster[0]})"
                                )
                                agent.avg_score -= 1.5

    # ==================================================================
    # PHASE 2: CROSS-EVALUATION
    # ==================================================================

    def _build_eval_task(self, evaluator: Agent, agents: list[Agent], question: str):
        """Build the evaluation prompt for one evaluator. Returns (evaluator, labels, label_to_agent, eval_prompt)."""
        others = [a for a in agents if a.name != evaluator.name]

        # Randomize order to prevent position bias
        shuffled = others.copy()
        random.shuffle(shuffled)

        # Build anonymized answer block
        labels = []
        label_to_agent = {}
        answer_block = ""
        for idx, other in enumerate(shuffled):
            label = f"Answer {chr(65 + idx)}"  # A, B, C, D, E
            labels.append(label)
            label_to_agent[label] = other
            answer_block += f"\n{label}:\n{other.response}\n"

        eval_prompt = (
            f"QUESTION: {question}\n\n"
            f"Here are {len(others)} answers from different people. "
            f"Score each answer from 1 to 10 based on quality, accuracy, "
            f"completeness, and clarity.\n"
            f"{answer_block}\n"
            f"Respond ONLY in this exact format, one per line:\n"
        )
        for label in labels:
            eval_prompt += f"{label}: <score>/10\n"

        return evaluator, labels, label_to_agent, eval_prompt

    def _run_single_eval(self, evaluator: Agent, labels: list, label_to_agent: dict,
                         eval_prompt: str, node_url=None, node_model=None) -> tuple[str, dict]:
        """Run one evaluator's scoring. Returns (evaluator_name, scores_map)."""
        raw_eval = generate_sync(
            evaluator.system_prompt
            + "\n\nYou are now evaluating other answers. Be fair but rigorous.",
            eval_prompt,
            MAX_TOKENS_EVALUATION,
            node_url=node_url,
            node_model=node_model,
        )

        # Parse scores
        scores_map = {}
        for label in labels:
            agent_target = label_to_agent[label]
            score = self._parse_score(raw_eval, label)
            if score is not None:
                scores_map[agent_target.name] = score
            else:
                scores_map[agent_target.name] = 5.0

        return evaluator.name, scores_map

    def _evaluate_all(self, question: str, agents: list[Agent]):
        """Sequential evaluation (single-node mode)."""
        for a in agents:
            a.scores_received = []

        all_evaluator_scores = {}

        for evaluator in agents:
            evaluator_obj, labels, label_to_agent, eval_prompt = self._build_eval_task(
                evaluator, agents, question
            )

            display.eval_start(evaluator.name, evaluator.emoji)

            name, scores_map = self._run_single_eval(
                evaluator_obj, labels, label_to_agent, eval_prompt
            )
            self.total_calls += 1

            all_evaluator_scores[name] = scores_map
            display.eval_done(evaluator.name, evaluator.emoji, scores_map)

        self._apply_bayesian_scores(agents, all_evaluator_scores)

    def _evaluate_distributed(self, question: str, agents: list[Agent]):
        """
        Distributed evaluation — each evaluator runs on a different node IN PARALLEL.
        This is the biggest speedup since N evaluators run simultaneously.
        """
        for a in agents:
            a.scores_received = []

        nodes = self.active_nodes

        display.show_info(f"⏳ Running {len(agents)} evaluations in parallel across {len(nodes)} node(s)...")

        # Build all evaluation tasks
        eval_tasks = []
        for i, evaluator in enumerate(agents):
            evaluator_obj, labels, label_to_agent, eval_prompt = self._build_eval_task(
                evaluator, agents, question
            )
            node = nodes[i % len(nodes)]
            eval_tasks.append((evaluator, evaluator_obj, labels, label_to_agent, eval_prompt, node))
            display.show_info(f"  📡 {evaluator.emoji} {evaluator.name} evaluating on [{node['name']}]")

        # Show all evaluators starting
        for evaluator, *_ in eval_tasks:
            display.eval_start(evaluator.name, evaluator.emoji)

        all_evaluator_scores = {}

        # Run evaluations in parallel
        def run_eval(task):
            evaluator, evaluator_obj, labels, label_to_agent, eval_prompt, node = task
            name, scores_map = self._run_single_eval(
                evaluator_obj, labels, label_to_agent, eval_prompt,
                node_url=node["url"], node_model=node["model"],
            )
            return evaluator, name, scores_map

        with ThreadPoolExecutor(max_workers=len(nodes)) as executor:
            futures = {
                executor.submit(run_eval, task): task[0]
                for task in eval_tasks
            }

            for future in as_completed(futures):
                try:
                    evaluator, name, scores_map = future.result()
                    all_evaluator_scores[name] = scores_map
                    display.eval_done(evaluator.name, evaluator.emoji, scores_map)
                    self.total_calls += 1
                except Exception as e:
                    evaluator = futures[future]
                    display.show_error(f"{evaluator.emoji} {evaluator.name} evaluation failed: {e}")
                    self.total_calls += 1

        self._apply_bayesian_scores(agents, all_evaluator_scores)

    def _apply_bayesian_scores(self, agents: list[Agent], all_evaluator_scores: dict):
        """Apply Bayesian weighted scoring from evaluation results."""
        display.show_info("Computing Bayesian evaluator weights...")

        weights = compute_evaluator_weights(all_evaluator_scores)
        weighted_scores = weighted_aggregate(all_evaluator_scores, weights)

        # Show evaluator reliability report
        report = get_evaluator_report(all_evaluator_scores, weights)
        display.show_evaluator_weights(report)

        # Apply weighted scores to agents
        for agent in agents:
            bayesian_score = weighted_scores.get(agent.name, 5.0)
            # Add any existing penalty (from embedding dedup)
            agent.avg_score = bayesian_score + min(agent.avg_score, 0)

    # ==================================================================
    # PHASE 3: ELIMINATION
    # ==================================================================

    def _parse_score(self, raw_text: str, label: str) -> float | None:
        """Extract a numerical score for a given label from the evaluation text."""
        patterns = [
            rf"{re.escape(label)}:\s*(\d+(?:\.\d+)?)\s*/\s*10",
            rf"{re.escape(label)}:\s*(\d+(?:\.\d+)?)",
            rf"{re.escape(label)}\s*[-–:]\s*(\d+(?:\.\d+)?)",
        ]
        for pattern in patterns:
            match = re.search(pattern, raw_text, re.IGNORECASE)
            if match:
                score = float(match.group(1))
                return min(max(score, 1.0), 10.0)
        return None

    def _get_standings(
        self, agents: list[Agent]
    ) -> list[tuple[str, str, float]]:
        """Get sorted standings: list of (emoji, name, avg_score) descending."""
        sorted_agents = sorted(agents, key=lambda a: a.avg_score, reverse=True)
        return [(a.emoji, a.name, a.avg_score) for a in sorted_agents]

    def _eliminate_lowest(self, agents: list[Agent]) -> Agent | None:
        """Eliminate the lowest-scoring agent. Uses any available node."""
        if not agents:
            return None

        lowest = min(agents, key=lambda a: a.avg_score)
        lowest.alive = False

        reason_prompt = (
            f"In one sentence, explain why this answer was the weakest:\n\n"
            f'"{lowest.response[:200]}"\n\n'
            f"Be specific about what made it poor."
        )
        node_url, node_model = self._get_any_node()
        reason = generate_sync(
            "You are a concise analyst.", reason_prompt, 80,
            node_url=node_url, node_model=node_model,
        )
        self.total_calls += 1

        display.show_elimination(lowest.name, lowest.emoji, reason)
        return lowest

    # ==================================================================
    # PHASE 4: MUTATION
    # ==================================================================

    def _mutate(
        self, eliminated: Agent | None, alive_agents: list[Agent], question: str
    ):
        """Breed a new agent from top performers. Uses any available node."""
        top2 = sorted(alive_agents, key=lambda a: a.avg_score, reverse=True)[:2]
        top2_alive = [a for a in top2 if a.alive]

        eliminated_info = ""
        if eliminated:
            eliminated_info = (
                f"\n\nThe eliminated agent had this personality:\n"
                f'"{eliminated.system_prompt}"\n'
                f"It was eliminated because its answer was weak."
            )

        parent_prompts = ""
        parent_names = []
        for a in top2_alive:
            parent_prompts += f'\n\nTop agent "{a.name}" personality:\n"{a.system_prompt}"'
            parent_names.append(a.name)

        mutation_prompt = (
            f"You are designing a new AI personality for answering questions.\n"
            f"The question context: {question[:100]}\n\n"
            f"Here are the top-performing agent personalities:{parent_prompts}"
            f"{eliminated_info}\n\n"
            f"Create a NEW unique personality that:\n"
            f"1. Inherits the strengths of the top agents\n"
            f"2. Avoids the weaknesses of the eliminated agent\n"
            f"3. Brings something NEW that none of them had\n\n"
            f"Respond in this exact format:\n"
            f"NAME: <one-word name>\n"
            f"PROMPT: <the system prompt for this new agent, 2-3 sentences>"
        )

        node_url, node_model = self._get_any_node()
        result = generate_sync(
            "You are an AI personality designer. Be creative and specific.",
            mutation_prompt,
            MAX_TOKENS_MUTATION,
            node_url=node_url, node_model=node_model,
        )
        self.total_calls += 1

        new_name, new_prompt = self._parse_mutation(result)
        new_agent = create_mutant_agent(new_name, new_prompt)
        self.agents.append(new_agent)

        save_mutant(new_name, new_prompt, parent_names)

        traits = new_prompt[:120] + "..." if len(new_prompt) > 120 else new_prompt
        display.show_mutation(new_name, traits, parent_names)

    def _parse_mutation(self, raw: str) -> tuple[str, str]:
        """Parse the mutation response into name and prompt."""
        name = "Evolved"
        prompt = raw

        name_match = re.search(r"NAME:\s*(.+)", raw, re.IGNORECASE)
        if name_match:
            name = name_match.group(1).strip().strip('"').split()[0]

        prompt_match = re.search(
            r"PROMPT:\s*(.+)", raw, re.IGNORECASE | re.DOTALL
        )
        if prompt_match:
            prompt = prompt_match.group(1).strip().strip('"')
            if len(prompt) > 500:
                prompt = prompt[:500]

        return name, prompt

    # ==================================================================
    # PHASE 5: SYNTHESIS
    # ==================================================================

    def _synthesize(self, question: str, top2: list[Agent]) -> str:
        """Merge the top 2 agents' answers into a final synthesis."""
        synthesis_prompt = (
            f"QUESTION: {question}\n\n"
            f"Here are the two best answers from a panel of experts:\n\n"
            f"ANSWER 1 (by {top2[0].name}):\n{top2[0].response}\n\n"
            f"ANSWER 2 (by {top2[1].name}):\n{top2[1].response}\n\n"
            f"Create a FINAL answer that combines the best elements of both. "
            f"Be comprehensive, accurate, and clear. "
            f"Do NOT mention the experts or that this is a synthesis. "
            f"Just give the best possible answer to the question."
        )

        node_url, node_model = self._get_any_node()
        result = generate_sync(
            "You are an expert synthesizer. Combine the best insights into one "
            "clear, comprehensive answer.",
            synthesis_prompt,
            MAX_TOKENS_SYNTHESIS,
            node_url=node_url, node_model=node_model,
        )
        self.total_calls += 1

        return result
