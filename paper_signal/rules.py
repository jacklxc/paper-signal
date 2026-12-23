"""Rule-based classification and extraction — no LLM needed.

Deterministic tools for:
- Thread classification (keyword matching)
- Model/method/dataset detection (whitelist)
- the researcher paper detection (S2 author ID)
- arXiv ID extraction from filenames/text
- Score estimation from keyword signals
"""

import re
import json
from typing import Optional

# ── Research Thread Taxonomy ─────────────────────────────────────────────────

THREAD_TAXONOMY = {
    "scientific_nlp": {
        "name": "Scientific Document NLP",
        "description": "Summarization, related work generation, citation recommendation, discourse analysis for scientific papers",
        "keywords": ["scientific summarization", "citation recommendation", "citation generation", "citation intent",
                     "related work", "scientific document", "discourse analysis", "argumentation mining",
                     "multi-document summarization", "literature review", "survey generation",
                     "scholarly document", "scientific text", "sci-nlp", "bibliometric"],
    },
    "rl_coding_agent": {
        "name": "RL for Coding Agents",
        "description": "RL environments, reward modeling, agentic training, post-training for code generation agents",
        "keywords": ["reinforcement learning", "coding agent", "code agent", "post-training",
                     "reward model", "SWE-bench", "sandbox", "agentic", "policy gradient", "RLHF",
                     "GRPO", "PPO", "self-play", "software engineering agent", "compiler feedback",
                     "execution environment", "execution feedback", "issue resolving", "SWE-"],
    },
    "llm_training": {
        "name": "LLM Training & Alignment",
        "description": "Post-training techniques, alignment, fine-tuning, instruction tuning for LLMs",
        "keywords": ["alignment", "fine-tuning", "RLHF", "DPO", "GRPO", "PPO", "instruction tuning",
                     "post-training", "supervised fine-tuning", "SFT", "preference optimization",
                     "reward modeling", "mixture of experts", "MoE", "distillation", "RLVR", "verifiable reward"],
    },
    "code_intelligence": {
        "name": "Code Intelligence & SE",
        "description": "Code generation, program synthesis, software engineering with AI, code understanding",
        "keywords": ["code generation", "program synthesis", "software engineering", "code understanding",
                     "code review", "bug fix", "program repair", "test generation", "code completion",
                     "Codex", "Copilot", "refactoring", "code intelligence", "repository-level"],
    },
    "retrieval_rag": {
        "name": "Retrieval & RAG",
        "description": "Retrieval-augmented generation, dense retrieval, knowledge grounding, search",
        "keywords": ["retrieval-augmented", "RAG", "dense retriever", "dense retrieval", "knowledge grounding",
                     "information retrieval", "BM25", "DPR", "Contriever", "ColBERT", "passage retrieval",
                     "reranking", "hybrid retrieval", "graph rag", "agentic rag"],
    },
    "llm_evaluation": {
        "name": "LLM Evaluation & Benchmarks",
        "description": "Evaluation methodology, benchmarks, metrics for language models and agents",
        "keywords": ["benchmark", "MMLU", "HumanEval", "SWE-bench", "LiveCodeBench", "eval harness",
                     "llm-as-a-judge", "leaderboard", "evaluation methodology", "contamination",
                     "calibration", "pass@k", "agent benchmark"],
    },
    "nlp_generation": {
        "name": "NLP Generation & Summarization",
        "description": "Text generation, abstractive summarization, long-form generation, controlled text",
        "keywords": ["summarization", "abstractive", "extractive", "long-form generation",
                     "controlled text generation", "paraphrase", "question generation", "NLG",
                     "faithfulness", "hallucination detection", "post-editing"],
    },
    "nlp_representation": {
        "name": "NLP Representation & Understanding",
        "description": "Language representation, embeddings, transformers, pretraining, encoders",
        "keywords": ["sentence embedding", "dense representation", "pretraining", "masked language",
                     "long-context", "context window", "sparse attention", "linear attention",
                     "state space", "tokenization", "interpretability", "mechanistic", "Longformer", "RoBERTa"],
    },
    "coding_agent_safety": {
        "name": "Coding Agent AI Safety",
        "description": "AI safety, prompt injection, sandbox escape, reward hacking, insecure code, and guardrails for coding agents",
        "keywords": ["prompt injection", "indirect injection", "sandbox escape", "coding agent safety",
                     "agent safety", "agent security", "malicious instruction", "jailbreak",
                     "reward hacking", "specification gaming", "scheming", "deception",
                     "guardrail", "insecure code", "vulnerability", "supply chain attack",
                     "misalignment", "corrigibility", "tool-use safety", "execution harness",
                     "red-teaming", "red teaming", "sabotage"],
    },
    "computer_use_rl": {
        "name": "Computer-Use RL Environments",
        "description": "RL environments, benchmarks, verifiable rewards, and post-training for GUI/OS/browser computer-use agents",
        "keywords": ["computer use", "computer-use", "gui agent", "os agent", "browser agent",
                     "web agent", "osworld", "webarena", "visualwebarena", "androidworld",
                     "mind2web", "workarena", "screen grounding", "gui grounding",
                     "desktop environment", "virtual machine", "interactive environment",
                     "trajectory rl", "online rl", "webvoyager", "cua"],
    },
    "ai_fusion": {
        "name": "AI for Magnetic Confinement Fusion",
        "description": "AI/ML methods for nuclear fusion — plasma control, tokamak optimization, disruption prediction, magnetic confinement",
        "keywords": ["fusion", "tokamak", "plasma", "magnetic confinement", "nuclear fusion",
                     "disruption prediction", "plasma control", "tokamak optimization",
                     "magnetohydrodynamics", "MHD", "neural plasma", "scrape-off layer",
                     "ELM", "H-mode", "ITER", "divertor", "gyrokinetic", "stellarator", "equilibrium reconstruction"],
    },
    "other_nlp_ml": {
        "name": "Other ML & Non-NLP",
        "description": "Papers in NLP/ML not fitting other threads",
        "keywords": [],
    },
    "my_own_papers": {
        "name": "My Own Papers",
        "description": "Papers authored by the configured researcher",
        "keywords": [],
    },
}


# ── Model / Method / Dataset Whitelist ───────────────────────────────────────

KNOWN_MODELS = [
    "BERT", "RoBERTa", "ELECTRA", "ALBERT", "ERNIE", "Longformer", "BigBird",
    "GPT", "GPT-2", "GPT-3", "GPT-3.5", "GPT-4", "GPT-4o", "GPT-4o-mini",
    "Codex", "Copilot", "Claude", "Claude 3", "Claude 3.5",
    "LLaMA", "LLaMA 2", "LLaMA 3", "LLaMA 3.1", "LLaMA 3.2",
    "Mistral", "Mixtral", "Gemma", "Gemini", "Gemini Pro", "Gemini Flash",
    "DeepSeek", "DeepSeek-R1", "DeepSeek-V2", "DeepSeek-V3", "DeepSeek-V4",
    "Qwen", "Qwen2", "Qwen2.5", "Qwen3", "Qwen3-Coder", "Qwen-Coder",
    "Kimi", "Kimi K2", "Kimi K1.5",
    "Yi", "Yi-Lightning", "Yi-Coder",
    "PaLM", "PaLM 2", "Chinchilla", "BLOOM", "OPT", "T5", "Flan-T5", "Flan-PaLM",
    "BART", "Pegasus", "LED", "BigBird-Pegasus",
    "Vicuna", "Alpaca", "CodeLlama", "StarCoder", "CodeGemma",
    "MiniMax", "MiniMax-M2", "MiniMax-01",
    "Phi", "Phi-3", "Phi-4", "Orca", "WizardCoder", "Magicoder",
    "CWM", "Cohere", "Command R", "Command R+",
    "o1", "o3", "o4-mini",  # OpenAI reasoning
]

KNOWN_METHODS = [
    "RLHF", "DPO", "PPO", "GRPO", "SFT", "RL",
    "Chain-of-Thought", "CoT", "Tree-of-Thoughts", "ReAct",
    "Retrieval-Augmented Generation", "RAG",
    "Fine-tuning", "Instruction Tuning", "LoRA", "QLoRA",
    "Transfer Learning", "Domain Adaptation",
    "Knowledge Distillation", "Teacher-Student",
    "Mixture of Experts", "MoE",
    "Contrastive Learning", "Self-Supervised Learning",
    "Reinforcement Learning", "Policy Gradient",
    "Monte Carlo Tree Search", "MCTS",
    "Beam Search", "Greedy Decoding", "Top-p", "Temperature Sampling",
    "Multi-Task Learning", "Curriculum Learning",
    "Adversarial Training", "Data Augmentation",
    "Ensemble", "Stacking", "Bagging",
    "Graph Neural Network", "GNN", "GCN", "GAT",
    "LSTM", "GRU", "BiLSTM", "Transformer", "Self-Attention", "Cross-Attention",
    "BM25", "TF-IDF", "Dense Retrieval", "Sparse Retrieval",
    "Self-Play", "Multi-Agent RL", "Multi-Agent",
    "Compiler Feedback", "Execution Feedback", "Execution-based",
    "Process Reward Model", "PRM", "Outcome Reward Model", "ORM",
    "Length Control", "Training Dynamics",
]

KNOWN_DATASETS = [
    "SWE-bench", "SWE-bench Lite", "SWE-bench Verified", "Multi-SWE-bench",
    "HumanEval", "MBPP", "CodeContests", "APPS",
    "MMLU", "MMLU-Pro", "GSM8K", "MATH", "ARC", "HellaSwag",
    "SQuAD", "Natural Questions", "TriviaQA", "HotpotQA",
    "CNN/DailyMail", "XSum", "PubMed", "arXiv", "WikiText",
    "GLUE", "SuperGLUE", "BigBench", "HELM",
    "AlpacaEval", "MT-Bench", "Chatbot Arena",
    "LiveCodeBench", "Codeforces", "LeetCode",
    "SciFact", "SciFact-Open", "SciTS", "SCITAB", "CORWA",
    "Pile", "C4", "The Stack", "StackOverflow",
    "SWE-rebench", "SWE-Universe", "SWT-Bench", "CooperBench",
    "EnvBench", "SWE-agent", "SWE-CI",
    "OSWorld", "WebArena", "VisualWebArena", "AndroidWorld", "Mind2Web", "WorkArena", "WebVoyager",
    "Doc2Repo", "NL2Repo", "CodeProjectEval",
    "TestGenEval", "CodeHalu", "CODE JUDGE",
    "MS^2", "SciXGen", "Semantic Scholar Open Research Corpus",
    "20 Newsgroups", "IMDB", "Amazon Reviews", "Yelp",
]


# ── Classification functions ─────────────────────────────────────────────────

def classify_threads(text: str, max_threads: int = 2) -> list[str]:
    """Classify a paper into research threads by keyword matching.

    Args:
        text: paper title + abstract + keywords (lowered)
        max_threads: max threads to return

    Returns:
        list of thread keys, e.g. ['scientific_nlp', 'rl_coding_agent']
    """
    text_lower = text.lower()
    scores = {}

    for thread_key, info in THREAD_TAXONOMY.items():
        if thread_key == "other_nlp_ml":
            continue
        match_count = 0
        for kw in info["keywords"]:
            kw_lower = kw.lower()
            if len(kw) <= 3:
                # Short keywords need word-boundary match
                if re.search(rf'\b{re.escape(kw_lower)}\b', text_lower):
                    match_count += 1
            elif kw_lower in text_lower:
                match_count += 1
        if match_count > 0:
            scores[thread_key] = match_count

    if not scores:
        return ["other_nlp_ml"]

    ranked = sorted(scores.items(), key=lambda x: -x[1])
    threshold = 2 if ranked[0][1] >= 3 else 1
    matched = [k for k, v in ranked if v >= threshold]
    if not matched:
        matched = [ranked[0][0]]

    return matched[:max_threads]


def _count_keyword_matches(text_lower: str, keywords: list[str]) -> list[str]:
    """Return list of keywords matched in text_lower using word-boundary guards for short tokens."""
    hits = []
    for kw in keywords:
        kw_lower = kw.lower()
        if len(kw_lower) <= 4 and kw_lower.isalpha():
            if re.search(rf'\b{re.escape(kw_lower)}\b', text_lower):
                hits.append(kw)
        elif kw_lower in text_lower:
            hits.append(kw)
    return hits


def estimate_topic_scores(text: str) -> dict:
    """Estimate per-topic relevance scores from keyword signals (0-5).
    Used as baseline before LLM refinement.

    Returns:
        dict like {'scientific_nlp': 3, 'rl_coding_agent': 0, ...}
    """
    text_lower = text.lower()
    scores = {}

    for thread_key, info in THREAD_TAXONOMY.items():
        if thread_key in ("other_nlp_ml", "my_own_papers"):
            continue
        match_count = len(_count_keyword_matches(text_lower, info["keywords"]))
        # Map match count to 0-5 scale
        if match_count >= 6:
            score = 5
        elif match_count >= 4:
            score = 4
        elif match_count >= 3:
            score = 3
        elif match_count >= 2:
            score = 2
        elif match_count >= 1:
            score = 1
        else:
            score = 0
        scores[thread_key] = score

    return scores


def screen_paper(text: str, min_score: int = 2, include_paused: bool = False) -> tuple[bool, int, dict, dict]:
    """Tight Stage 1 rule filter to avoid sending off-topic papers to the LLM.

    Returns (passed, max_score, scores_by_topic, matched_keywords_by_topic).
    """
    from . import topic_map as _topic_map

    paused_set = _topic_map.get_paused_topics()
    text_lower = text.lower()
    scores = {}
    matches = {}
    for thread_key, info in THREAD_TAXONOMY.items():
        if thread_key in ("other_nlp_ml", "my_own_papers"):
            continue
        if not include_paused and thread_key in paused_set:
            continue
        hits = _count_keyword_matches(text_lower, info["keywords"])
        if hits:
            matches[thread_key] = hits
        n = len(hits)
        scores[thread_key] = 5 if n >= 6 else 4 if n >= 4 else 3 if n >= 3 else 2 if n >= 2 else 1 if n == 1 else 0
    max_score = max(scores.values()) if scores else 0
    return (max_score >= min_score, max_score, scores, matches)


def is_avoided_venue(venue: str, avoid_venues: Optional[list[str]] = None) -> bool:
    """Return True if venue/repository matches user's negative filter list (e.g. Zenodo)."""
    v = (venue or "").strip().lower()
    if not v:
        return False
    from . import config as _config
    blocked = avoid_venues if avoid_venues is not None else _config.get_avoid_venues()
    return any(b.lower() in v for b in blocked if b)


def extract_known_tags(text: str) -> dict:
    """Extract models, methods, and datasets via whitelist matching.

    Returns:
        {'model': ['BERT', 'GPT-4'], 'method': ['RLHF', 'DPO'], 'dataset': ['SWE-bench']}
    """
    text_lower = text.lower()
    models = []
    methods = []
    datasets = []

    for m in KNOWN_MODELS:
        if m.lower() in text_lower:
            models.append(m)
    for m in KNOWN_METHODS:
        if m.lower() in text_lower:
            methods.append(m)
    for d in KNOWN_DATASETS:
        if d.lower() in text_lower:
            datasets.append(d)

    return {"model": models, "method": methods, "dataset": datasets}


def extract_arxiv_id(text: str, filename: str) -> Optional[str]:
    """Extract arXiv ID from filename or text."""
    m = re.search(r"(\d{4}\.\d{4,5})", filename)
    if m:
        return m.group(1)
    m = re.search(r"arXiv:(\d{4}\.\d{4,5})", text[:3000])
    if m:
        return m.group(1)
    return None


def is_own_paper(
    authors: list[str],
    s2_author_ids: Optional[list[str]] = None,
    aliases: Optional[list[str]] = None,
    own_s2_ids: Optional[list[str]] = None,
) -> bool:
    """Check if the configured researcher is among a paper's authors.

    Reads aliases/IDs from profile JSON or env vars (LRA_AUTHOR_ALIASES / LRA_S2_AUTHOR_IDS)
    when not explicitly supplied.
    """
    from . import config as _config
    target_aliases = aliases if aliases is not None else _config.get_own_author_aliases()
    target_ids = own_s2_ids if own_s2_ids is not None else _config.get_own_s2_author_ids()

    for name in authors or []:
        nl = (name or "").lower()
        for alias in target_aliases:
            al = alias.lower().strip()
            if not al:
                continue
            parts = al.split()
            if al in nl or (len(parts) >= 2 and all(pt in nl for pt in parts)):
                return True
    if s2_author_ids and target_ids:
        id_set = set(target_ids)
        if any(aid in id_set for aid in s2_author_ids):
            return True
    return False




def merge_s2_metadata(s2_data: dict, analysis: dict) -> dict:
    """Merge S2 structured metadata with DeepSeek analysis.

    S2 provides verified: title, authors, year, abstract, venue, citations.
    DeepSeek provides: core_contribution, methodology, topic_scores, tags.

    Returns merged dict suitable for papers table + structured storage.
    """
    merged = {}

    # Factual: prefer S2
    merged["title"] = s2_data.get("title") or analysis.get("title", "")
    merged["authors"] = s2_data.get("authors") or analysis.get("authors", [])
    merged["year"] = s2_data.get("year") or analysis.get("year", "")
    merged["abstract"] = s2_data.get("abstract") or analysis.get("abstract", "")
    merged["url"] = s2_data.get("url") or analysis.get("url", "")
    merged["arxiv_id"] = s2_data.get("arxiv_id") or analysis.get("arxiv_id")

    # Analysis: prefer DeepSeek
    merged["core_contribution"] = analysis.get("core_contribution", "")
    merged["methodology"] = analysis.get("methodology", "")
    merged["key_findings"] = analysis.get("key_findings", [])
    merged["strengths"] = analysis.get("strengths", [])
    merged["weaknesses"] = analysis.get("weaknesses", [])
    merged["topic_scores"] = analysis.get("topic_scores", {})
    merged["primary_topic"] = analysis.get("primary_topic", "")
    merged["primary_score"] = analysis.get("primary_topic_score", 0)
    merged["relevance_rationale"] = analysis.get("relevance_rationale", "")

    # Tags: combine whitelist + DeepSeek
    rule_tags = extract_known_tags(
        merged["title"] + " " + merged["abstract"] + " " + merged.get("methodology", "")
    )
    ds_tags = {
        "models_used": analysis.get("models_used", []),
        "methods_used": analysis.get("methods_used", []),
        "datasets_used": analysis.get("datasets_used", []),
    }
    merged["tags"] = {
        "model": list(set(rule_tags["model"] + ds_tags["models_used"])),
        "method": list(set(rule_tags["method"] + ds_tags["methods_used"])),
        "dataset": list(set(rule_tags["dataset"] + ds_tags["datasets_used"])),
    }

    # the researcher detection
    merged["is_own_paper"] = is_own_paper(merged["authors"])

    # S2 metadata
    merged["s2_citations"] = s2_data.get("citation_count", 0)
    merged["s2_venue"] = s2_data.get("venue", "")
    merged["s2_fields"] = s2_data.get("fields_of_study", [])
    merged["s2_paper_id"] = s2_data.get("s2_id", "")

    return merged


# ── Unified dedup & arXiv ID ──────────────────────────────────────────────────

def canonical_arxiv_id(text_or_id: str) -> Optional[str]:
    """Extract a canonical arXiv ID (without version) from filename, text, or raw ID.

    Handles:
      - filenames: 2504.02234v1.pdf → 2504.02234
      - text: arXiv:2504.02234 → 2504.02234
      - direct IDs: 2504.02234v2 → 2504.02234
    """
    if not text_or_id:
        return None
    m = re.search(r"(\d{4}\.\d{4,5})(?:v\d+)?", text_or_id)
    return m.group(1) if m else None


def dedup_lookup(conn, file_hash: Optional[str] = None,
                 arxiv_id: Optional[str] = None,
                 title: Optional[str] = None) -> Optional[str]:
    """Unified dedup: check DB for an existing paper by hash, arXiv ID, or title.

    Returns existing paper_id or None.

    Priority: arXiv ID > SHA256 hash > normalized title.
    """
    # arXiv ID lookup
    if arxiv_id:
        row = conn.execute(
            "SELECT id FROM papers WHERE id = ?", (arxiv_id,)
        ).fetchone()
        if row:
            return row["id"]

    # SHA256 hash lookup
    if file_hash:
        row = conn.execute(
            "SELECT id FROM papers WHERE json_extract(metadata, '$.file_hash') = ?",
            (file_hash,),
        ).fetchone()
        if row:
            return row["id"]

    # Normalized title lookup
    if title:
        norm = _normalize_title(title)
        if len(norm) > 10:
            titles = conn.execute(
                "SELECT id, title FROM papers WHERE LENGTH(title) > 10"
            ).fetchall()
            for t in titles:
                if norm == _normalize_title(t["title"] or ""):
                    return t["id"]

    return None


def _normalize_title(title: str) -> str:
    """Normalize a title for comparison: lowercase, strip non-alphanumeric, truncate."""
    return re.sub(r'[^a-zA-Z0-9 ]', '', title.lower())[:40]
