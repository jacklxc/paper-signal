"""Shared topic key ↔ thread name mapping. Single source of truth.

Import from any module: from .topic_map import TOPIC_MAP, TOPIC_KEY_TO_NAME, NAME_TO_TOPIC_KEY
"""

# Topic key → thread name (for display and DB matching)
TOPIC_MAP = {
    "scientific_nlp": "Scientific Document NLP",
    "rl_coding_agent": "RL for Coding Agents",
    "llm_training": "LLM Training & Alignment",
    "code_intelligence": "Code Intelligence & SE",
    "retrieval_rag": "Retrieval & RAG",
    "llm_evaluation": "LLM Evaluation & Benchmarks",
    "nlp_generation": "NLP Generation & Summarization",
    "nlp_representation": "NLP Representation & Understanding",
    "ai_fusion": "AI for Magnetic Confinement Fusion",
    "coding_agent_safety": "Coding Agent AI Safety",
    "computer_use_rl": "Computer-Use RL Environments",
    "other_nlp_ml": "Other ML & Non-NLP",
    "my_own_papers": "My Own Papers",
}

# Convenience aliases
TOPIC_KEY_TO_NAME = TOPIC_MAP

NAME_TO_TOPIC_KEY = {v: k for k, v in TOPIC_MAP.items()}

from . import config as _config


def get_paused_topics() -> frozenset[str]:
    """Dynamic paused topic set (configured via LRA_PAUSED_TOPICS or profile JSON)."""
    return _config.get_paused_topics()


# Snapshot kept for backward compatibility (prefer get_paused_topics() at runtime).
PAUSED_TOPICS = get_paused_topics()

# All topic keys that aren't catch-all
CORE_TOPIC_KEYS = [
    k for k in TOPIC_MAP
    if k not in ("other_nlp_ml", "my_own_papers")
]

# Active core topics (excludes paused directions)
ACTIVE_CORE_TOPIC_KEYS = [
    k for k in CORE_TOPIC_KEYS
    if k not in PAUSED_TOPICS
]

# Two-level topic hierarchy (大方向 -> 细分方向) — single source of truth
# Keeps existing topic_key values unchanged so DB rows remain 100% compatible.
TOPIC_TREE = [
    {
        "key": "pillar_coding_agents",
        "name": "Coding Agents & RL",
        "zh": "编码 Agent 与 RL",
        "children": [
            "rl_coding_agent",
            "code_intelligence",
            "coding_agent_safety",
            "computer_use_rl",
        ],
    },
    {
        "key": "pillar_llm_core",
        "name": "LLM Training & Eval",
        "zh": "LLM 训练与评测",
        "children": [
            "llm_training",
            "llm_evaluation",
            "nlp_representation",
        ],
    },
    {
        "key": "pillar_sci_rag",
        "name": "Scientific NLP & RAG",
        "zh": "科学文献与检索",
        "children": [
            "scientific_nlp",
            "retrieval_rag",
            "nlp_generation",
        ],
    },
    {
        "key": "pillar_meta",
        "name": "Personal & Archive",
        "zh": "个人与归档",
        "children": [
            "my_own_papers",
            "ai_fusion",
            "other_nlp_ml",
        ],
    },
]

TOPIC_PARENT = {
    child: pillar["key"]
    for pillar in TOPIC_TREE
    for child in pillar["children"]
}

PILLAR_CHILDREN = {
    pillar["key"]: list(pillar["children"])
    for pillar in TOPIC_TREE
}


def get_topic_tree(include_paused: bool = False) -> list[dict]:
    """Return TOPIC_TREE enriched with display labels and paused flags."""
    paused_set = get_paused_topics()
    result = []
    for pillar in TOPIC_TREE:
        children = []
        for tk in pillar["children"]:
            paused = tk in paused_set
            if paused and not include_paused:
                continue
            children.append({
                "key": tk,
                "name": topic_key_to_name(tk),
                "paused": paused,
            })
        if children:
            result.append({
                "key": pillar["key"],
                "name": pillar["name"],
                "zh": pillar["zh"],
                "children": children,
            })
    return result


def resolve_topic_filter(topic_key: str = "", pillar_key: str = "", include_paused: bool = False) -> list[str]:
    """Expand a single topic or parent pillar key into concrete topic keys."""
    paused_set = get_paused_topics()
    if topic_key:
        if not include_paused and topic_key in paused_set:
            return []
        return [topic_key]
    if pillar_key and pillar_key in PILLAR_CHILDREN:
        keys = PILLAR_CHILDREN[pillar_key]
        return keys if include_paused else [k for k in keys if k not in paused_set]
    return []

# Display name → topic key (for dashboard)
TOPIC_DISPLAY_MAP = NAME_TO_TOPIC_KEY


def topic_key_to_name(topic_key: str) -> str:
    """Convert a topic key to its canonical display name."""
    return TOPIC_MAP.get(topic_key, topic_key.replace("_", " ").title())


def name_to_topic_key(name: str) -> str:
    """Convert a thread display name to topic key."""
    return NAME_TO_TOPIC_KEY.get(name, name.lower().replace(" ", "_"))
