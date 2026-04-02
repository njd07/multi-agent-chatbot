"""Embedding-based analysis — cosine similarity, diversity, and deduplication."""

import math
import requests
from config import OLLAMA_URL, MODEL_NAME, DISTRIBUTED, OLLAMA_NODES


def get_embedding(text: str, node_url: str = None, node_model: str = None) -> list[float]:
    """Get embedding vector for a text string via Ollama.
    Uses the specified node_url or falls back to OLLAMA_URL.
    """
    url = node_url if node_url else OLLAMA_URL
    model = node_model if node_model else MODEL_NAME

    resp = requests.post(
        f"{url}/api/embeddings",
        json={"model": model, "prompt": text},
        headers={"ngrok-skip-browser-warning": "true", "User-Agent": "Council/1.0"},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("embedding", [])


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0

    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))

    if mag_a == 0 or mag_b == 0:
        return 0.0

    return dot / (mag_a * mag_b)


def build_similarity_matrix(
    embeddings: list[list[float]],
) -> list[list[float]]:
    """
    Build an NxN cosine similarity matrix from a list of embeddings.
    Returns matrix[i][j] = cosine similarity between embedding i and j.
    """
    n = len(embeddings)
    matrix = [[0.0] * n for _ in range(n)]

    for i in range(n):
        matrix[i][i] = 1.0  # self-similarity
        for j in range(i + 1, n):
            sim = cosine_similarity(embeddings[i], embeddings[j])
            matrix[i][j] = sim
            matrix[j][i] = sim

    return matrix


def find_redundant_pairs(
    names: list[str], matrix: list[list[float]], threshold: float = 0.92
) -> list[tuple[str, str, float]]:
    """
    Find pairs of agents whose answers are too similar.
    Returns list of (name_a, name_b, similarity) where similarity > threshold.
    """
    n = len(matrix)
    pairs = []

    for i in range(n):
        for j in range(i + 1, n):
            if matrix[i][j] > threshold:
                pairs.append((names[i], names[j], matrix[i][j]))

    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs


def cluster_responses(
    names: list[str], matrix: list[list[float]], threshold: float = 0.85
) -> list[list[str]]:
    """
    Simple single-linkage clustering of responses based on similarity.
    Groups agents whose answers are similar into clusters.

    Returns list of clusters, where each cluster is a list of agent names.
    Agents within a cluster gave essentially the same answer.
    """
    n = len(matrix)
    visited = [False] * n
    clusters = []

    for i in range(n):
        if visited[i]:
            continue

        # BFS to find all connected nodes above threshold
        cluster = [i]
        visited[i] = True
        queue = [i]

        while queue:
            node = queue.pop(0)
            for j in range(n):
                if not visited[j] and matrix[node][j] > threshold:
                    visited[j] = True
                    cluster.append(j)
                    queue.append(j)

        clusters.append([names[idx] for idx in cluster])

    return clusters


def compute_diversity_score(matrix: list[list[float]]) -> float:
    """
    Compute overall diversity score for the group (0.0 to 1.0).
    1.0 = all answers are completely different.
    0.0 = all answers are identical.

    Uses average of off-diagonal similarities, inverted.
    """
    n = len(matrix)
    if n < 2:
        return 1.0

    total_sim = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total_sim += matrix[i][j]
            count += 1

    avg_similarity = total_sim / count if count > 0 else 0.0
    return round(1.0 - avg_similarity, 3)
