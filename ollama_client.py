"""Ollama REST API client with streaming support and multi-node dispatch."""

import json
import requests
from config import OLLAMA_URL, MODEL_NAME, DISTRIBUTED, OLLAMA_NODES

# Required header to bypass ngrok free-tier browser warning (403 Forbidden)
NGROK_HEADERS = {"ngrok-skip-browser-warning": "true", "User-Agent": "Council/1.0"}


def _resolve_node(node_url=None, node_model=None):
    """Resolve which URL and model to use for a request."""
    url = node_url if node_url else OLLAMA_URL
    model = node_model if node_model else MODEL_NAME
    return url, model


def generate_stream(system_prompt: str, user_prompt: str, max_tokens: int = 300,
                    node_url: str = None, node_model: str = None):
    """
    Stream tokens from Ollama. Yields each token string as it arrives.
    If node_url is provided, hits that specific Ollama instance.
    """
    url, model = _resolve_node(node_url, node_model)

    payload = {
        "model": model,
        "system": system_prompt,
        "prompt": user_prompt,
        "stream": True,
        "options": {
            "num_predict": max_tokens,
            "temperature": 0.7,
        },
    }

    try:
        resp = requests.post(
            f"{url}/api/generate",
            json=payload,
            headers=NGROK_HEADERS,
            stream=True,
            timeout=120,
        )
        resp.raise_for_status()

        full_response = ""
        for line in resp.iter_lines():
            if line:
                chunk = json.loads(line)
                token = chunk.get("response", "")
                if token:
                    full_response += token
                    yield token
                if chunk.get("done", False):
                    break

        return full_response

    except requests.ConnectionError:
        raise ConnectionError(
            f"Cannot connect to Ollama at {url}. Is it running? Start with: ollama serve"
        )
    except requests.Timeout:
        raise TimeoutError(f"Ollama request timed out after 120 seconds (node: {url}).")


def generate_sync(system_prompt: str, user_prompt: str, max_tokens: int = 300,
                  node_url: str = None, node_model: str = None) -> str:
    """
    Non-streaming generation. Returns the full response as a string.
    If node_url is provided, hits that specific Ollama instance.
    """
    url, model = _resolve_node(node_url, node_model)

    payload = {
        "model": model,
        "system": system_prompt,
        "prompt": user_prompt,
        "stream": False,
        "options": {
            "num_predict": max_tokens,
            "temperature": 0.7,
        },
    }

    try:
        resp = requests.post(
            f"{url}/api/generate",
            json=payload,
            headers=NGROK_HEADERS,
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()

    except requests.ConnectionError:
        raise ConnectionError(
            f"Cannot connect to Ollama at {url}. Is it running? Start with: ollama serve"
        )
    except requests.Timeout:
        raise TimeoutError(f"Ollama request timed out after 120 seconds (node: {url}).")


def check_node_health(node_url: str) -> dict:
    """Check if an Ollama node is reachable and what models it has."""
    try:
        resp = requests.get(f"{node_url}/api/tags", headers=NGROK_HEADERS, timeout=5)
        resp.raise_for_status()
        data = resp.json()
        models = [m["name"] for m in data.get("models", [])]
        return {"url": node_url, "online": True, "models": models}
    except Exception as e:
        return {"url": node_url, "online": False, "error": str(e)}


def get_available_nodes() -> list[dict]:
    """
    Check all configured nodes and return list of healthy ones.
    Used on startup to validate the distributed cluster.
    """
    if not DISTRIBUTED:
        # Single-node mode — just check localhost
        return [check_node_health(OLLAMA_URL)]

    results = []
    for node in OLLAMA_NODES:
        health = check_node_health(node["url"])
        health["name"] = node.get("name", node["url"])
        health["config_model"] = node.get("model", MODEL_NAME)
        results.append(health)
    return results
