"""Research Dashboard — web UI for the Paper Discovery Agent.

Usage:
    python -m paper_signal.dashboard
    then open http://localhost:8080
"""

import json
import sqlite3
import os
from flask import Flask, jsonify, send_from_directory

from . import config as _config
from . import db as _db

app = Flask(__name__)

DB_PATH = _config.get_db_path()


def _db_connect():
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


# ── API routes ────────────────────────────────────────────────────────────────

@app.route("/api/overview")
def api_overview():
    conn = _db_connect()
    total = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    threaded = conn.execute(
        "SELECT COUNT(DISTINCT paper_id) FROM thread_papers"
    ).fetchone()[0]
    notes = conn.execute(
        "SELECT COUNT(*) FROM notes WHERE type = 'deep_read'"
    ).fetchone()[0]
    ideas = conn.execute("SELECT COUNT(*) FROM research_ideas").fetchone()[0]

    # Score distribution from per-topic scores
    scores = {}
    for row in conn.execute(
        "SELECT score, COUNT(DISTINCT paper_id) c FROM paper_topic_scores GROUP BY score ORDER BY score"
    ):
        scores[row["score"]] = row["c"]

    must_read = 0
    skim = 0
    for row in conn.execute("SELECT metadata FROM papers"):
        try:
            meta = json.loads(row["metadata"] or "{}")
        except (ValueError, TypeError):
            meta = {}
        tier = meta.get("triage_tier")
        if tier == "must_read":
            must_read += 1
        elif tier == "skim":
            skim += 1

    learnings_count = conn.execute(
        "SELECT COUNT(*) FROM notes WHERE type IN ('macro_learning', 'topic_brief')"
    ).fetchone()[0]

    from . import topic_map as _topic_map
    conn.close()
    return jsonify({
        "total_papers": total,
        "threaded_papers": threaded,
        "deep_read_notes": notes,
        "research_ideas": ideas,
        "must_read_count": must_read,
        "skim_count": skim,
        "learnings_count": learnings_count,
        "paused_topics": sorted(_topic_map.get_paused_topics()),
        "researcher_name": _config.get_researcher_name(),
        "score_distribution": scores,
    })


@app.route("/api/threads")
def api_threads():
    from . import topic_map as _topic_map
    conn = _db_connect()
    rows = conn.execute("""
        SELECT t.id, t.name, t.description,
               COUNT(tp.paper_id) as paper_count
        FROM threads t
        LEFT JOIN thread_papers tp ON t.id = tp.thread_id
        GROUP BY t.id
        ORDER BY paper_count DESC
    """).fetchall()
    conn.close()
    out = []
    paused_set = _topic_map.get_paused_topics()
    for r in rows:
        tk = _topic_map.name_to_topic_key(r["name"] or "")
        out.append({
            "id": r["id"],
            "name": r["name"],
            "topic_key": tk,
            "paused": tk in paused_set,
            "desc": r["description"],
            "count": r["paper_count"],
        })
    return jsonify(out)


@app.route("/api/topic-tree")
def api_topic_tree():
    """Return hierarchical topic tree (大方向 -> 细分方向) with live counts & must_read badges."""
    from flask import request
    from . import topic_map as _topic_map

    include_paused = request.args.get("include_paused", "0") in ("1", "true", "yes")
    conn = _db_connect()

    # Count papers per thread name (mapped to topic_key)
    thread_counts = {}
    thread_ids = {}
    for r in conn.execute("""
        SELECT t.id, t.name, COUNT(tp.paper_id) AS c
        FROM threads t
        LEFT JOIN thread_papers tp ON t.id = tp.thread_id
        GROUP BY t.id
    """).fetchall():
        tk = _topic_map.name_to_topic_key(r["name"] or "")
        thread_counts[tk] = thread_counts.get(tk, 0) + r["c"]
        thread_ids[tk] = r["id"]

    # Also count primary_topic & must_read from papers metadata / topic scores
    score_counts = {}
    must_counts = {}
    rows = conn.execute("""
        SELECT p.id, p.metadata,
               (SELECT topic_key FROM paper_topic_scores WHERE paper_id = p.id ORDER BY score DESC LIMIT 1) AS primary_topic
        FROM papers p
    """).fetchall()
    conn.close()

    for r in rows:
        try:
            meta = json.loads(r["metadata"] or "{}")
        except (ValueError, TypeError):
            meta = {}
        tk = meta.get("primary_topic") or r["primary_topic"] or ""
        if not tk:
            continue
        score_counts[tk] = score_counts.get(tk, 0) + 1
        if str(meta.get("triage_tier") or "").lower() == "must_read":
            must_counts[tk] = must_counts.get(tk, 0) + 1

    tree = _topic_map.get_topic_tree(include_paused=include_paused)
    for pillar in tree:
        p_count = 0
        p_must = 0
        for child in pillar["children"]:
            tk = child["key"]
            c = max(thread_counts.get(tk, 0), score_counts.get(tk, 0))
            m = must_counts.get(tk, 0)
            child["count"] = c
            child["must_read"] = m
            child["thread_id"] = thread_ids.get(tk)
            p_count += c
            p_must += m
        pillar["count"] = p_count
        pillar["must_read"] = p_must
    return jsonify(tree)


@app.route("/api/papers")
def api_papers():
    from flask import request
    from . import topic_map as _topic_map

    thread_id = request.args.get("thread_id")
    min_score = request.args.get("min_score", 0, type=int)
    limit = request.args.get("limit", 50, type=int)
    offset = request.args.get("offset", 0, type=int)
    topic_filter = request.args.get("topic") or ""
    pillar_filter = request.args.get("pillar") or ""
    include_paused = request.args.get("include_paused", "0") in ("1", "true", "yes")

    conn = _db_connect()
    params = []
    # Get best score from paper_topic_scores (not legacy assessments)
    q = """
        SELECT p.id, p.title, substr(p.abstract, 1, 300) as abstract_preview,
               p.published_date, p.url,
               (SELECT MAX(score) FROM paper_topic_scores WHERE paper_id = p.id) as best_score,
               (SELECT topic_key FROM paper_topic_scores WHERE paper_id = p.id ORDER BY score DESC LIMIT 1) as primary_topic
        FROM papers p
        WHERE 1=1
    """

    expanded = _topic_map.resolve_topic_filter(topic_filter, pillar_filter, include_paused=include_paused)
    if thread_id:
        q += " AND p.id IN (SELECT paper_id FROM thread_papers WHERE thread_id = ?)"
        params.append(thread_id)
    elif expanded:
        placeholders = ",".join("?" for _ in expanded)
        q += f" AND p.id IN (SELECT paper_id FROM paper_topic_scores WHERE topic_key IN ({placeholders}) AND score >= ?)"
        params.extend(expanded)
        params.append(max(min_score, 1))
    elif pillar_filter:
        q += " AND 1=0"
    elif min_score > 0:
        q += " AND p.id IN (SELECT paper_id FROM paper_topic_scores WHERE score >= ?)"
        params.append(min_score)

    # Recency-aware ranking: recent+relevant papers surface to top
    q += """ ORDER BY
             CASE WHEN p.published_date >= date('now', '-30 days') THEN best_score + 2
                  WHEN p.published_date >= date('now', '-90 days') THEN best_score + 1
                  ELSE best_score
             END DESC,
             p.published_date DESC"""
    q += " LIMIT ? OFFSET ?"
    params.extend([limit, offset])

    rows = conn.execute(q, params).fetchall()
    conn.close()

    from . import rules
    topic_names = {k: v["name"] for k, v in rules.THREAD_TAXONOMY.items()}

    return jsonify([{
        "id": r["id"],
        "title": r["title"] or "",
        "abstract": r["abstract_preview"] or "",
        "year": (r["published_date"] or "")[:4],
        "url": r["url"] or "",
        "score": r["best_score"],
        "primary_topic": r["primary_topic"] or "",
        "rationale": "",
    } for r in rows])


@app.route("/api/papers/<paper_id>")
def api_paper_detail(paper_id):
    conn = _db_connect()
    paper = conn.execute(
        "SELECT * FROM papers WHERE id = ?", (paper_id,)
    ).fetchone()
    if not paper:
        conn.close()
        return jsonify({"error": "not found"}), 404

    assessments = conn.execute(
        "SELECT * FROM assessments WHERE paper_id = ? ORDER BY assessed_at DESC", (paper_id,)
    ).fetchall()

    notes = conn.execute("""
        SELECT n.* FROM notes n
        JOIN note_papers np ON n.id = np.note_id
        WHERE np.paper_id = ?
        ORDER BY n.created_at DESC
    """, (paper_id,)).fetchall()

    threads = conn.execute("""
        SELECT t.name FROM threads t
        JOIN thread_papers tp ON t.id = tp.thread_id
        WHERE tp.paper_id = ?
    """, (paper_id,)).fetchall()

    conn.close()

    # Get metadata and topic scores
    conn2 = _db_connect()
    metadata = {}
    try:
        meta_raw = conn2.execute("SELECT metadata FROM papers WHERE id = ?", (paper_id,)).fetchone()
        if meta_raw and meta_raw["metadata"]:
            metadata = json.loads(meta_raw["metadata"])
    except:
        pass

    topic_scores = {}
    try:
        for row in conn2.execute("SELECT topic_key, score FROM paper_topic_scores WHERE paper_id = ?", (paper_id,)):
            topic_scores[row["topic_key"]] = row["score"]
    except:
        pass
    conn2.close()

    p = dict(paper)
    return jsonify({
        "paper": {
            "id": p["id"],
            "title": p["title"],
            "source": p["source"],
            "authors": json.loads(p.get("authors", "[]")),
            "abstract": p["abstract"],
            "url": p["url"],
            "published_date": p["published_date"],
            "categories": json.loads(p.get("categories", "[]")),
            "local_path": p.get("local_path", ""),
            "metadata": metadata,
            "topic_scores": topic_scores,
            "is_seed": bool(p.get("is_seed", False)),
        },
        "assessments": [dict(a) for a in assessments],
        "notes": [dict(n) for n in notes],
        "threads": [t["name"] for t in threads],
    })


@app.route("/api/ideas")
def api_ideas():
    conn = _db_connect()
    rows = conn.execute(
        "SELECT * FROM research_ideas ORDER BY priority DESC, updated_at DESC"
    ).fetchall()
    conn.close()
    return jsonify([{
        "id": r["id"], "title": r["title"], "description": r["description"],
        "status": r["status"], "priority": r["priority"],
        "confidence": r["confidence"],
        "source_papers": json.loads(r.get("source_paper_ids", "[]")),
        "action_items": json.loads(r.get("action_items", "[]")),
        "updated_at": r["updated_at"],
    } for r in rows])


@app.route("/api/graph")
def api_graph():
    """Return graph data: papers as nodes, threads and connections as edges."""
    conn = _db_connect()
    thread_id = __import__('flask').request.args.get("thread_id")
    limit = __import__('flask').request.args.get("limit", 60, type=int)

    # Papers (nodes)
    params = []
    q = """
        SELECT p.id, p.title, COALESCE(a.relevance_score, 0) as score,
               (SELECT GROUP_CONCAT(t.name, ', ') FROM thread_papers tp2
                JOIN threads t ON t.id = tp2.thread_id WHERE tp2.paper_id = p.id) as threads
        FROM papers p
        LEFT JOIN (SELECT paper_id, MAX(relevance_score) as relevance_score
                   FROM assessments GROUP BY paper_id) a ON p.id = a.paper_id
    """
    if thread_id:
        q += " WHERE p.id IN (SELECT paper_id FROM thread_papers WHERE thread_id = ?)"
        params.append(thread_id)
    q += " ORDER BY a.relevance_score DESC LIMIT ?"
    params.append(limit)

    nodes = []
    seen = set()
    for row in conn.execute(q, params):
        sid = row["id"]
        if sid in seen:
            continue
        seen.add(sid)
        nodes.append({
            "id": sid,
            "label": (row["title"] or sid)[:50],
            "score": row["score"] or 0,
            "threads": (row["threads"] or ""),
        })

    # Edges: paper-to-thread as edges
    edges = []
    for row in conn.execute("""
        SELECT tp.paper_id, t.name as thread_name
        FROM thread_papers tp JOIN threads t ON t.id = tp.thread_id
        WHERE tp.paper_id IN ({})
    """.format(','.join('?' for _ in seen)), list(seen)):
        edges.append({
            "source": row["paper_id"],
            "target": "thread:" + row["thread_name"],
            "type": "thread",
        })

    # Edges: paper-to-paper connections
    for row in conn.execute("""
        SELECT paper_a, paper_b, relation_type FROM connections
        WHERE paper_a IN ({}) AND paper_b IN ({})
        LIMIT 200
    """.format(','.join('?' for _ in seen), ','.join('?' for _ in seen)),
            list(seen) + list(seen)):
        edges.append({
            "source": row["paper_a"],
            "target": row["paper_b"],
            "type": row["relation_type"],
        })

    # Add thread nodes
    for row in conn.execute("""
        SELECT DISTINCT t.name FROM threads t
        JOIN thread_papers tp ON t.id = tp.thread_id
        WHERE tp.paper_id IN ({})
    """.format(','.join('?' for _ in seen)), list(seen)):
        tid = "thread:" + row["name"]
        if tid not in seen:
            seen.add(tid)
            nodes.append({
                "id": tid,
                "label": row["name"],
                "score": -1,  # thread nodes
                "threads": "",
            })

    conn.close()
    return jsonify({"nodes": list(nodes), "edges": edges})


@app.route("/api/search")
def api_search():
    """Search papers by author, tag, or full-text."""
    q = __import__('flask').request.args.get("q", "")
    stype = __import__('flask').request.args.get("type", "all")
    if not q:
        return jsonify([])

    conn = _db_connect()
    results = []

    if stype in ("author", "all"):
        results.extend(_db.search_by_author(conn, q))
    if stype in ("tag", "all"):
        results.extend(_db.search_by_tag(conn, q))
    if stype == "all":
        rows = conn.execute(
            "SELECT id, title, published_date FROM papers WHERE title LIKE ? LIMIT 20",
            (f"%{q}%",),
        ).fetchall()
        results.extend([{"id": r["id"], "title": r["title"], "published_date": r["published_date"] or ""} for r in rows])

    conn.close()
    seen = set()
    out = []
    for r in results:
        if r["id"] not in seen:
            seen.add(r["id"])
            out.append(r)
    return jsonify(out[:30])


@app.route("/api/score-dist")
def api_score_dist():
    """Return score distribution, optionally filtered by thread."""
    thread_id = __import__('flask').request.args.get("thread_id")
    conn = _db_connect()

    if thread_id:
        # Get scores for papers in this thread, from the topic most relevant to it
        thread = conn.execute("SELECT name FROM threads WHERE id = ?", (thread_id,)).fetchone()
        if thread:
            # Match thread name to topic_key
            topic_map = {
                "Scientific Document NLP": "scientific_nlp",
                "RL for Coding Agents": "rl_coding_agent",
                "LLM Training & Alignment": "llm_training",
                "Code Intelligence & SE": "code_intelligence",
                "Retrieval & RAG": "retrieval_rag",
                "LLM Evaluation & Benchmarks": "llm_evaluation",
                "NLP Generation & Summarization": "nlp_generation",
                "NLP Representation & Understanding": "nlp_representation",
            }
            topic_key = topic_map.get(thread["name"])
            if topic_key:
                rows = conn.execute(
                    "SELECT score, COUNT(*) c FROM paper_topic_scores WHERE topic_key = ? GROUP BY score ORDER BY score",
                    (topic_key,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT score, COUNT(DISTINCT paper_id) c FROM paper_topic_scores WHERE paper_id IN (SELECT paper_id FROM thread_papers WHERE thread_id = ?) GROUP BY score ORDER BY score",
                    (thread_id,),
                ).fetchall()
        else:
            rows = []
    else:
        rows = conn.execute(
            "SELECT score, COUNT(DISTINCT paper_id) c FROM paper_topic_scores GROUP BY score ORDER BY score",
        ).fetchall()

    scores = {row["score"]: row["c"] for row in rows}
    conn.close()
    return jsonify(scores)


@app.route("/api/mindmap")
def api_mindmap():
    """Generate a mind map tree from the database."""
    thread_id = __import__('flask').request.args.get("thread_id")
    conn = _db_connect()

    # Root node
    thread_name = "All Research"
    if thread_id:
        row = conn.execute("SELECT name FROM threads WHERE id = ?", (thread_id,)).fetchone()
        if row:
            thread_name = row["name"]

    root = {"name": thread_name, "children": [], "color": "#6366f1", "size": 12}

    # Top papers as direct children
    q = """SELECT p.id, p.title, pts.topic_key, pts.score
           FROM papers p
           JOIN paper_topic_scores pts ON p.id = pts.paper_id"""
    params = []
    if thread_id:
        topic_row = conn.execute("SELECT name FROM threads WHERE id = ?", (thread_id,)).fetchone()
        if topic_row:
            topic_map = {"Scientific Document NLP": "scientific_nlp", "RL for Coding Agents": "rl_coding_agent",
                         "LLM Training & Alignment": "llm_training", "Code Intelligence & SE": "code_intelligence",
                         "Retrieval & RAG": "retrieval_rag", "LLM Evaluation & Benchmarks": "llm_evaluation",
                         "NLP Generation & Summarization": "nlp_generation", "NLP Representation & Understanding": "nlp_representation"}
            tk = topic_map.get(topic_row["name"])
            if tk:
                q += " WHERE pts.topic_key = ?"
                params = [tk]
    q += " ORDER BY pts.score DESC LIMIT 12"
    papers = conn.execute(q, params).fetchall()

    for p in papers:
        score = p["score"]
        color = "#a78bfa" if score >= 5 else "#34d399" if score >= 4 else "#fbbf24" if score >= 3 else "#4b5563"
        paper_node = {
            "name": (p["title"] or "")[:40] + "...",
            "paperId": p["id"],
            "color": color,
            "size": 4 + score,
            "tooltip": f"{p['title']} [score: {score}]",
            "children": [],
        }
        # Add method/model tags as sub-nodes
        tags = conn.execute(
            "SELECT tag, tag_type FROM paper_tags WHERE paper_id = ? LIMIT 4", (p["id"],)
        ).fetchall()
        for t in tags:
            paper_node["children"].append({
                "name": f"[{t['tag_type'][:1].upper()}]{t['tag'][:20]}",
                "size": 3,
                "color": "#6366f1" if t["tag_type"] == "model" else "#34d399" if t["tag_type"] == "method" else "#fbbf24",
                "fontSize": 9,
            })
        root["children"].append(paper_node)

    conn.close()
    return jsonify(root)


@app.route("/api/brainstorm", methods=["POST"])
def api_brainstorm():
    """Generate new research ideas from top-scoring papers in a selected thread."""
    req = __import__('flask').request
    thread_id = req.form.get("thread_id") or (req.get_json(silent=True) or {}).get("thread_id")
    conn = _db_connect()
    topic_map = {"Scientific Document NLP": "scientific_nlp", "RL for Coding Agents": "rl_coding_agent",
                 "LLM Training & Alignment": "llm_training", "Code Intelligence & SE": "code_intelligence",
                 "Retrieval & RAG": "retrieval_rag", "LLM Evaluation & Benchmarks": "llm_evaluation",
                 "NLP Generation & Summarization": "nlp_generation", "NLP Representation & Understanding": "nlp_representation"}

    papers = []
    if thread_id:
        row = conn.execute("SELECT name FROM threads WHERE id = ?", (thread_id,)).fetchone()
        if row:
            tk = topic_map.get(row["name"])
            if tk:
                papers = conn.execute(
                    """SELECT p.id, p.title, p.full_text FROM papers p
                       JOIN paper_topic_scores pts ON p.id = pts.paper_id
                       WHERE pts.topic_key = ? AND pts.score >= 3 AND p.full_text IS NOT NULL AND p.full_text != ''
                       ORDER BY pts.score DESC LIMIT 5""", (tk,)).fetchall()
    else:
        papers = conn.execute("SELECT id, title, full_text FROM papers WHERE full_text IS NOT NULL AND full_text != '' ORDER BY fetched_at DESC LIMIT 5").fetchall()
    conn.close()

    if not papers:
        return jsonify({"ideas": [], "message": "No papers with full text"})

    conn2 = _db_connect()
    existing = conn2.execute("SELECT title, description FROM research_ideas WHERE status NOT IN ('abandoned', 'published') ORDER BY priority DESC LIMIT 10").fetchall()
    existing_str = "\n".join(f"  - {r['title']}: {r['description'][:100]}" for r in existing)
    conn2.close()

    summaries = []
    for p in papers:
        t = (p["full_text"] or "")[:8000]
        summaries.append(f"Paper: {p['title']}\nID: {p['id']}\nExcerpt: {t[:1000]}...")

    prompt = f"""Brainstorm 3-5 novel research ideas for {_config.get_researcher_name()}.

Papers:
{paper_summaries}

Existing ideas (don't duplicate):
{existing_ideas}

Return JSON: {{"ideas": [{{"title": "idea title", "description": "2-3 sentences", "priority": 3, "confidence": "medium", "action_items": ["step 1"]}}]}}""".format(
        paper_summaries=chr(10).join(summaries),
        existing_ideas=existing_str or '(none)'
    )

    try:
        from . import deepseek_client as _llm
        data = _llm.brainstorm_ideas(
            paper_summaries=[{"id": p["id"], "title": p["title"], "excerpt": (p["full_text"] or "")[:8000]} for p in papers],
            existing_ideas=existing_str,
            thread_context=f"Focus on thread: {row['name']}" if thread_id and row else "",
        )

        conn3 = _db_connect()
        from . import ideas as _ideas
        for idea in data.get("ideas", []):
            _ideas.create_idea(title=idea["title"], description=idea.get("description",""), status="backlog",
                              priority=idea.get("priority",3), confidence=idea.get("confidence","medium"),
                              source_paper_ids=[p["id"] for p in papers[:2]], action_items=idea.get("action_items",[]))
        conn3.close()
        return jsonify({"ideas": data.get("ideas", []), "count": len(data.get("ideas", []))})
    except Exception as e:
        return jsonify({"ideas": [], "error": str(e)})


@app.route("/api/tags-stats")
def api_tags_stats():
    """Returns tag clouds, author stats, topic heatmap, and the researcher papers."""
    conn = _db_connect()
    thread_id = __import__('flask').request.args.get("thread_id")

    # Tag clouds
    model_tags = {}
    method_tags = {}
    dataset_tags = {}
    tag_where = ""
    tag_params = []
    if thread_id:
        tag_where = "WHERE paper_id IN (SELECT paper_id FROM thread_papers WHERE thread_id = ?)"
        tag_params = [thread_id]

    for row in conn.execute(
        f"SELECT tag_type, tag, COUNT(*) c FROM paper_tags {tag_where} GROUP BY tag_type, tag ORDER BY c DESC",
        tag_params,
    ):
        tag = row["tag"]
        count = row["c"]
        if row["tag_type"] == "model":
            model_tags[tag] = count
        elif row["tag_type"] == "method":
            method_tags[tag] = count
        elif row["tag_type"] == "dataset":
            dataset_tags[tag] = count

    # Author stats
    authors = []
    for row in conn.execute(
        "SELECT author_name, COUNT(*) c FROM paper_authors GROUP BY author_name ORDER BY c DESC LIMIT 30"
    ):
        authors.append({"name": row["author_name"], "count": row["c"]})

    # Per-topic score distribution
    topic_heatmap = {}
    for row in conn.execute(
        "SELECT topic_key, score, COUNT(*) c FROM paper_topic_scores GROUP BY topic_key, score ORDER BY topic_key, score DESC"
    ):
        tk = row["topic_key"]
        if tk not in topic_heatmap:
            topic_heatmap[tk] = {}
        topic_heatmap[tk][row["score"]] = row["c"]

    # the researcher papers
    researcher = []
    for row in conn.execute(
        "SELECT id, title, published_date FROM papers WHERE json_extract(metadata, '$.is_own_paper') = 1 ORDER BY published_date DESC"
    ):
        researcher.append({"id": row["id"], "title": row["title"], "year": (row["published_date"] or "")[:4]})

    conn.close()
    return jsonify({
        "tags": {"model": model_tags, "method": method_tags, "dataset": dataset_tags},
        "authors": authors,
        "topic_heatmap": topic_heatmap,
        "own_papers": researcher,
    })


@app.route("/api/triage")
def api_triage():
    """Return papers ranked by read_value (attention triage), hiding paused topics by default."""
    from flask import request
    from . import rules, topic_map as _topic_map

    tier_filter = (request.args.get("tier") or "must_read").strip().lower()
    topic_filter = (request.args.get("topic") or "").strip()
    pillar_filter = (request.args.get("pillar") or "").strip()
    include_paused = request.args.get("include_paused", "0") in ("1", "true", "yes")
    limit = min(request.args.get("limit", 80, type=int), 200)
    allowed_topics = set(_topic_map.resolve_topic_filter(topic_filter, pillar_filter, include_paused=include_paused)) if (topic_filter or pillar_filter) else None

    conn = _db_connect()
    rows = conn.execute("""
        SELECT p.id, p.title, substr(p.abstract, 1, 350) as abstract_preview,
               p.published_date, p.url, p.source, p.is_seed, p.metadata, p.fetched_at,
               (SELECT MAX(score) FROM paper_topic_scores WHERE paper_id = p.id) as rel_score,
               (SELECT topic_key FROM paper_topic_scores WHERE paper_id = p.id ORDER BY score DESC LIMIT 1) as primary_topic,
               (SELECT feedback FROM feedback WHERE paper_id = p.id ORDER BY created_at DESC LIMIT 1) as last_feedback
        FROM papers p
        ORDER BY p.published_date DESC, p.fetched_at DESC
        LIMIT 500
    """).fetchall()
    conn.close()

    topic_names = {k: v["name"] for k, v in rules.THREAD_TAXONOMY.items()}
    items = []
    counts = {"must_read": 0, "skim": 0, "skip": 0, "untriaged": 0}

    for r in rows:
        try:
            meta = json.loads(r["metadata"] or "{}")
        except (ValueError, TypeError):
            meta = {}
        primary_topic = meta.get("primary_topic") or r["primary_topic"] or ""
        if not include_paused and primary_topic in _topic_map.get_paused_topics():
            continue
        if allowed_topics is not None and primary_topic not in allowed_topics:
            continue

        rel_score = r["rel_score"] if r["rel_score"] is not None else int(meta.get("primary_score") or 0)
        tier = str(meta.get("triage_tier") or "").lower()
        rv = meta.get("read_value")
        is_triaged = tier in ("must_read", "skim", "skip")
        if is_triaged:
            counts[tier] += 1
        else:
            counts["untriaged"] += 1
            tier = "untriaged"
            if rv is None:
                rv = rel_score

        if tier_filter != "all" and tier != tier_filter:
            continue

        aid = rules.canonical_arxiv_id(r["id"]) or meta.get("arxiv_id") or ""
        arxiv_url = f"https://arxiv.org/abs/{aid}" if aid else ""
        doi = meta.get("doi") or ""
        doi_url = doi if doi.startswith("http") else (f"https://doi.org/{doi}" if doi else "")

        items.append({
            "id": r["id"],
            "title": r["title"] or "",
            "primary_topic": primary_topic,
            "topic_name": topic_names.get(primary_topic, primary_topic.replace("_", " ")),
            "published_date": (r["published_date"] or "")[:10],
            "venue": meta.get("venue") or meta.get("s2_venue") or "",
            "citations": int(meta.get("s2_citations") or 0),
            "relevance_score": int(rel_score or 0),
            "read_value": int(rv or 0),
            "triage_tier": tier,
            "triage_by": meta.get("triage_by") or "heuristic",
            "learning": meta.get("learning") or meta.get("abstract_short") or "",
            "why_read_or_skip": meta.get("why_read_or_skip") or meta.get("relevance_rationale") or "",
            "abstract_preview": r["abstract_preview"] or "",
            "url": r["url"] or arxiv_url or doi_url,
            "arxiv_url": arxiv_url,
            "doi_url": doi_url,
            "is_seed": bool(r["is_seed"]),
            "last_feedback": r["last_feedback"] or "",
        })

    items.sort(key=lambda x: (1 if x["triage_by"] != "heuristic" else 0, x["read_value"], x["published_date"], x["relevance_score"]), reverse=True)
    return jsonify({"counts": counts, "items": items[:limit]})


@app.route("/api/learnings")
def api_learnings():
    """Return macro_learning digests and topic_brief dossiers."""
    from flask import request
    limit = min(request.args.get("limit", 20, type=int), 50)
    conn = _db_connect()
    rows = conn.execute(
        """SELECT id, type, content, status, created_at
           FROM notes
           WHERE type IN ('macro_learning', 'topic_brief', 'strategic_summary')
           ORDER BY created_at DESC
           LIMIT ?""",
        (limit,),
    ).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@app.route("/api/papers/<paper_id>/feedback", methods=["POST"])
def api_paper_feedback(paper_id):
    """Record user feedback (read, star, skip, seed) directly from dashboard."""
    from flask import request
    body = request.get_json(silent=True) or {}
    action = str(body.get("action") or "").strip().lower()
    note = str(body.get("note") or "").strip()
    if action not in ("read", "star", "skip", "seed", "like", "dislike"):
        return jsonify({"error": f"invalid action: {action}"}), 400

    conn = _db.get_connection(DB_PATH)
    try:
        if not _db.paper_exists(conn, paper_id):
            return jsonify({"error": "paper not found"}), 404
        _db.save_feedback(conn, paper_id, action, note or None)
        if action == "seed":
            conn.execute("UPDATE papers SET is_seed = 1 WHERE id = ?", (paper_id,))
        if action == "skip":
            row = conn.execute("SELECT metadata FROM papers WHERE id = ?", (paper_id,)).fetchone()
            meta = json.loads(row["metadata"] or "{}") if (row and row["metadata"]) else {}
            meta["triage_tier"] = "skip"
            _db.save_metadata(conn, paper_id, meta)
        conn.commit()
        return jsonify({"ok": True, "paper_id": paper_id, "action": action})
    finally:
        conn.close()


@app.route("/api/verdicts", methods=["POST"])
def api_apply_verdicts():
    """Apply triage verdicts + macro learnings over loopback (avoids TCC blocks in agent subprocesses)."""
    from flask import request
    from . import daily_pipeline as _dp

    body = request.get_json(silent=True) or {}
    if not isinstance(body.get("verdicts"), list) and not isinstance(body.get("macro_learnings"), list):
        return jsonify({"error": "missing verdicts or macro_learnings"}), 400
    source_label = str(body.get("source") or "hermes_muse").strip() or "hermes_muse"

    conn = _db.get_connection(DB_PATH)
    try:
        res = _dp._apply_verdicts_to_db(conn, body, source_label=source_label)
        conn.commit()
        return jsonify({"ok": True, **res})
    finally:
        conn.close()


@app.route("/")
def index():
    return _html_page()


@app.route("/paper/<paper_id>")
def paper_page(paper_id):
    return _html_page()


def _html_page():
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Research Signal Cockpit</title>
<style>
:root {
  --bg: #0b0e14; --panel: #131823; --card: #171d2a; --border: #263044;
  --text: #e5e7eb; --muted: #94a3b8; --accent: #7c8cff; --green: #34d399;
  --amber: #fbbf24; --slate: #64748b; --red: #f87171;
}
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
header { background: var(--panel); border-bottom: 1px solid var(--border); padding: 16px 28px; display: flex; justify-content: space-between; align-items: center; gap: 16px; position: sticky; top: 0; z-index: 20; }
header h1 { font-size: 17px; font-weight: 600; letter-spacing: 0.2px; }
header .sub { font-size: 12px; color: var(--muted); }
.stats { display: flex; gap: 20px; }
.stat { text-align: center; }
.stat .num { font-size: 20px; font-weight: 700; color: var(--accent); }
.stat .num.green { color: var(--green); }
.stat .label { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }

.layout { display: grid; grid-template-columns: 264px 1fr; min-height: calc(100vh - 68px); }
aside { background: var(--panel); border-right: 1px solid var(--border); padding: 16px 10px; }
.aside-title { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.6px; padding: 4px 10px 8px; }
.pillar-group { margin-bottom: 6px; }
.pillar-row { display: flex; justify-content: space-between; align-items: center; gap: 6px; padding: 7px 8px; border-radius: 6px; cursor: pointer; font-size: 13px; font-weight: 600; color: #f1f5f9; }
.pillar-row:hover, .pillar-row.active { background: #1e2638; color: #fff; }
.pillar-left { display: flex; align-items: center; gap: 5px; min-width: 0; }
.caret { display: inline-block; width: 14px; text-align: center; color: var(--muted); font-size: 11px; user-select: none; flex-shrink: 0; }
.pillar-label { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pillar-children { margin-left: 12px; border-left: 1px solid #222b3d; padding-left: 6px; margin-top: 2px; }
.pillar-children.collapsed { display: none; }
.thread-item { display: flex; justify-content: space-between; align-items: center; gap: 6px; padding: 5px 8px; border-radius: 6px; cursor: pointer; font-size: 12px; color: #cbd5e1; margin-bottom: 1px; }
.thread-item:hover, .thread-item.active { background: #1e2638; color: #fff; }
.thread-item.paused { opacity: 0.45; }
.count-wrap { display: flex; align-items: center; gap: 4px; flex-shrink: 0; }
.must-dot { font-size: 10px; font-weight: 700; padding: 0 5px; border-radius: 999px; background: rgba(52,211,153,0.18); color: var(--green); }
.thread-count { font-size: 11px; color: var(--muted); font-weight: 500; }
.pause-toggle { display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); padding: 10px 10px 0; margin-top: 8px; border-top: 1px solid var(--border); cursor: pointer; }

main { padding: 20px 28px 60px; max-width: 1180px; }
.tabs { display: flex; gap: 6px; border-bottom: 1px solid var(--border); margin-bottom: 18px; }
.tab { padding: 9px 14px; font-size: 13px; color: var(--muted); cursor: pointer; border-bottom: 2px solid transparent; }
.tab:hover { color: var(--text); }
.tab.active { color: #fff; border-bottom-color: var(--accent); font-weight: 600; }

.toolbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 16px; }
.pill { background: var(--card); border: 1px solid var(--border); color: var(--muted); padding: 5px 12px; border-radius: 999px; font-size: 12px; cursor: pointer; }
.pill.active { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
.search-box { display: flex; gap: 8px; margin-bottom: 16px; }
.search-box input, .search-box select { background: var(--card); border: 1px solid var(--border); color: var(--text); padding: 7px 12px; border-radius: 8px; font-size: 13px; }
.search-box input { flex: 1; }
button.btn { background: #232c40; border: 1px solid var(--border); color: var(--text); padding: 5px 11px; border-radius: 6px; font-size: 12px; cursor: pointer; }
button.btn:hover { border-color: var(--accent); color: #fff; }
button.btn.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
button.btn.done { background: #14332a; border-color: #246652; color: var(--green); }

.card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 15px 18px; margin-bottom: 12px; }
.card-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 6px; }
.card-title { font-size: 15px; font-weight: 600; color: #f8fafc; cursor: pointer; }
.card-title:hover { color: var(--accent); }
.badges { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; flex-shrink: 0; }
.badge { font-size: 11px; padding: 2px 8px; border-radius: 999px; font-weight: 600; }
.badge.must_read { background: rgba(52,211,153,0.16); color: var(--green); border: 1px solid rgba(52,211,153,0.35); }
.badge.skim { background: rgba(251,191,36,0.14); color: var(--amber); border: 1px solid rgba(251,191,36,0.3); }
.badge.skip { background: rgba(100,116,139,0.18); color: var(--slate); border: 1px solid rgba(100,116,139,0.3); }
.badge.meta { background: #1e2638; color: #cbd5e1; font-weight: 500; }
.meta-line { font-size: 12px; color: var(--muted); margin-bottom: 8px; }
.learning { font-size: 13px; color: #e2e8f0; margin-bottom: 5px; }
.reason { font-size: 12px; color: var(--muted); margin-bottom: 10px; }
.card-actions { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }
.links a { font-size: 12px; color: #93c5fd; text-decoration: none; margin-right: 12px; }
.links a:hover { text-decoration: underline; }
.btns { display: flex; gap: 6px; }

.note-body { white-space: pre-wrap; font-size: 13px; color: #dbe2ef; line-height: 1.65; }
.kanban { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; }
.col { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
.col h3 { font-size: 12px; text-transform: uppercase; color: var(--muted); margin-bottom: 10px; letter-spacing: 0.5px; }
.idea-card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 10px; margin-bottom: 8px; font-size: 12px; }
.tag-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; }
.tag-chip { display: inline-block; background: #1e2638; border: 1px solid var(--border); border-radius: 6px; padding: 3px 8px; font-size: 12px; margin: 3px; color: #cbd5e1; }
.empty { color: var(--muted); padding: 28px; text-align: center; font-size: 13px; }
.modal-bg { position: fixed; inset: 0; background: rgba(0,0,0,0.65); display: none; align-items: center; justify-content: center; z-index: 50; padding: 20px; }
.modal { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; max-width: 780px; width: 100%; max-height: 85vh; overflow-y: auto; padding: 22px 26px; }
.modal h2 { font-size: 17px; margin-bottom: 8px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Research Signal Cockpit</h1>
    <div class="sub" id="header-sub">先判断值不值得读，再决定花不花时间</div>
  </div>
  <div class="stats">
    <div class="stat"><div class="num green" id="st-must">-</div><div class="label">必读</div></div>
    <div class="stat"><div class="num" id="st-skim">-</div><div class="label">略读</div></div>
    <div class="stat"><div class="num" id="st-learn">-</div><div class="label">宏观洞察</div></div>
    <div class="stat"><div class="num" id="st-total">-</div><div class="label">总库</div></div>
  </div>
</header>

<div class="layout">
  <aside>
    <div class="aside-title">研究方向</div>
    <div id="thread-list"></div>
    <label class="pause-toggle" id="pause-toggle-wrap">
      <input type="checkbox" id="toggle-paused" onchange="onTogglePaused()">
      显示已暂停方向
    </label>
  </aside>

  <main>
    <div class="tabs">
      <div class="tab active" data-tab="triage" onclick="switchTab('triage')">今日必读 (Triage)</div>
      <div class="tab" data-tab="learnings" onclick="switchTab('learnings')">宏观洞察 (Learnings)</div>
      <div class="tab" data-tab="library" onclick="switchTab('library')">全部论文库 (Library)</div>
      <div class="tab" data-tab="ideas" onclick="switchTab('ideas')">Idea Board</div>
      <div class="tab" data-tab="tags" onclick="switchTab('tags')">标签与作者</div>
    </div>

    <section id="tab-triage">
      <div class="toolbar">
        <span class="pill active" data-tier="must_read" onclick="setTier('must_read')">必读 Must Read (<span id="c-must">0</span>)</span>
        <span class="pill" data-tier="skim" onclick="setTier('skim')">略读 Skim (<span id="c-skim">0</span>)</span>
        <span class="pill" data-tier="skip" onclick="setTier('skip')">跳过 Skip (<span id="c-skip">0</span>)</span>
        <span class="pill" data-tier="untriaged" onclick="setTier('untriaged')">待判读 (<span id="c-untriaged">0</span>)</span>
        <span class="pill" data-tier="all" onclick="setTier('all')">全部</span>
      </div>
      <div id="triage-list"><div class="empty">Loading...</div></div>
    </section>

    <section id="tab-learnings" style="display:none">
      <div id="learnings-list"><div class="empty">Loading...</div></div>
    </section>

    <section id="tab-library" style="display:none">
      <div class="search-box">
        <input id="searchInput" placeholder="搜索标题 / 方法 / 作者..." onkeydown="if(event.key==='Enter')doSearch()">
        <select id="searchType">
          <option value="all">全部</option>
          <option value="title">标题</option>
          <option value="author">作者</option>
          <option value="tag">标签</option>
        </select>
        <button class="btn primary" onclick="doSearch()">搜索</button>
      </div>
      <div id="library-list"><div class="empty">Loading...</div></div>
    </section>

    <section id="tab-ideas" style="display:none">
      <div class="toolbar">
        <button class="btn primary" onclick="runBrainstorm()">Brainstorm 新 Idea</button>
      </div>
      <div id="ideas-board" class="kanban"><div class="empty">Loading...</div></div>
    </section>

    <section id="tab-tags" style="display:none">
      <div id="tags-panel" class="tag-grid"><div class="empty">Loading...</div></div>
    </section>
  </main>
</div>

<div class="modal-bg" id="modal-bg" onclick="if(event.target===this)closeModal()">
  <div class="modal" id="modal-content"></div>
</div>

<script>
const API = '/api';
let currentTab = 'triage';
let currentTier = 'must_read';
let currentTopic = '';
let currentPillar = '';
let currentThreadId = '';
let includePaused = false;
const collapsedPillars = new Set(['pillar_meta']);

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function init() {
  const ov = await fetch(API + '/overview').then(r => r.json());
  document.getElementById('st-must').textContent = ov.must_read_count ?? 0;
  document.getElementById('st-skim').textContent = ov.skim_count ?? 0;
  document.getElementById('st-learn').textContent = ov.learnings_count ?? 0;
  document.getElementById('st-total').textContent = ov.total_papers ?? 0;
  const paused = ov.paused_topics || [];
  if (paused.length) {
    document.getElementById('header-sub').textContent = '先判断值不值得读，再决定花不花时间 · 已暂停: ' + paused.join(', ');
  } else {
    document.getElementById('pause-toggle-wrap').style.display = 'none';
  }
  await loadThreads();
  await loadTriage();
}

async function loadThreads() {
  const tree = await fetch(API + '/topic-tree?include_paused=' + (includePaused ? '1' : '0')).then(r => r.json());
  let html = `<div class="pillar-row ${!currentTopic && !currentPillar ? 'active' : ''}" style="margin-bottom:6px" onclick="selectAll()"><span>全部活跃方向</span></div>`;
  for (const p of tree) {
    const isCollapsed = collapsedPillars.has(p.key);
    const pActive = currentPillar === p.key && !currentTopic ? 'active' : '';
    const pMust = p.must_read > 0 ? `<span class="must-dot" title="必读">${p.must_read}</span>` : '';
    html += `<div class="pillar-group">
      <div class="pillar-row ${pActive}" onclick="selectPillar('${esc(p.key)}')">
        <span class="pillar-left">
          <span class="caret" onclick="event.stopPropagation();togglePillar('${esc(p.key)}')">${isCollapsed ? '▸' : '▾'}</span>
          <span class="pillar-label" title="${esc(p.name)}">${esc(p.zh || p.name)}</span>
        </span>
        <span class="count-wrap">${pMust}<span class="thread-count">${p.count}</span></span>
      </div>
      <div class="pillar-children ${isCollapsed ? 'collapsed' : ''}">`;
    for (const c of p.children) {
      const cActive = currentTopic === c.key ? 'active' : '';
      const pausedCls = c.paused ? 'paused' : '';
      const suffix = c.paused ? ' (暂停)' : '';
      const cMust = c.must_read > 0 ? `<span class="must-dot">${c.must_read}</span>` : '';
      html += `<div class="thread-item ${cActive} ${pausedCls}" onclick="selectThread('${esc(c.thread_id || '')}','${esc(c.key)}','${esc(p.key)}')">
        <span class="pillar-label" title="${esc(c.name)}">${esc(c.name)}${suffix}</span>
        <span class="count-wrap">${cMust}<span class="thread-count">${c.count}</span></span>
      </div>`;
    }
    html += `</div></div>`;
  }
  document.getElementById('thread-list').innerHTML = html;
}

function togglePillar(key) {
  if (collapsedPillars.has(key)) collapsedPillars.delete(key);
  else collapsedPillars.add(key);
  loadThreads();
}

function selectAll() {
  currentThreadId = '';
  currentTopic = '';
  currentPillar = '';
  loadThreads();
  refreshCurrentTab();
}

function selectPillar(pillarKey) {
  currentThreadId = '';
  currentTopic = '';
  currentPillar = pillarKey;
  collapsedPillars.delete(pillarKey);
  loadThreads();
  refreshCurrentTab();
}

function onTogglePaused() {
  includePaused = document.getElementById('toggle-paused').checked;
  loadThreads();
  refreshCurrentTab();
}

function selectThread(id, topicKey, pillarKey) {
  currentThreadId = id;
  currentTopic = topicKey;
  currentPillar = pillarKey || '';
  loadThreads();
  refreshCurrentTab();
}

function refreshCurrentTab() {
  if (currentTab === 'triage') loadTriage();
  else if (currentTab === 'library') loadLibrary();
  else if (currentTab === 'tags') loadTags();
}

function switchTab(tab) {
  currentTab = tab;
  document.querySelectorAll('.tab').forEach(el => el.classList.toggle('active', el.dataset.tab === tab));
  for (const t of ['triage','learnings','library','ideas','tags']) {
    document.getElementById('tab-' + t).style.display = t === tab ? 'block' : 'none';
  }
  if (tab === 'triage') loadTriage();
  if (tab === 'learnings') loadLearnings();
  if (tab === 'library') loadLibrary();
  if (tab === 'ideas') loadIdeas();
  if (tab === 'tags') loadTags();
}

function setTier(tier) {
  currentTier = tier;
  document.querySelectorAll('.pill[data-tier]').forEach(el => el.classList.toggle('active', el.dataset.tier === tier));
  loadTriage();
}

async function loadTriage() {
  const qs = new URLSearchParams({
    tier: currentTier,
    include_paused: includePaused ? '1' : '0',
    topic: currentTopic,
    pillar: currentTopic ? '' : currentPillar,
  });
  const data = await fetch(API + '/triage?' + qs).then(r => r.json());
  document.getElementById('c-must').textContent = data.counts.must_read;
  document.getElementById('c-skim').textContent = data.counts.skim;
  document.getElementById('c-skip').textContent = data.counts.skip;
  document.getElementById('c-untriaged').textContent = data.counts.untriaged;
  if (!data.items.length) {
    document.getElementById('triage-list').innerHTML = '<div class="empty">当前筛选下没有论文 — 省下注意力。</div>';
    return;
  }
  document.getElementById('triage-list').innerHTML = data.items.map(p => {
    const links = [];
    if (p.arxiv_url) links.push(`<a href="${esc(p.arxiv_url)}" target="_blank">arXiv</a>`);
    if (p.doi_url) links.push(`<a href="${esc(p.doi_url)}" target="_blank">DOI</a>`);
    if (!links.length && p.url) links.push(`<a href="${esc(p.url)}" target="_blank">原文</a>`);
    const fb = p.last_feedback || '';
    return `<div class="card" id="card-${esc(p.id)}">
      <div class="card-top">
        <div class="card-title" onclick="openPaper('${esc(p.id)}')">${esc(p.title)}</div>
        <div class="badges">
          <span class="badge ${esc(p.triage_tier)}">${p.triage_tier === 'must_read' ? '必读' : (p.triage_tier === 'skim' ? '略读' : (p.triage_tier === 'skip' ? '跳过' : '待判读'))} ${p.read_value}/5</span>
          <span class="badge meta">相关 ${p.relevance_score}/5</span>
        </div>
      </div>
      <div class="meta-line">${esc(p.topic_name)} · ${esc(p.venue || 'arXiv')} · ${esc(p.published_date || '')}${p.citations ? ' · 引用 ' + p.citations : ''} · 判读: ${esc(p.triage_by)}${p.is_seed ? ' · Seed' : ''}</div>
      ${p.learning ? `<div class="learning"><b>Learning：</b>${esc(p.learning)}</div>` : ''}
      ${p.why_read_or_skip ? `<div class="reason">${esc(p.why_read_or_skip)}</div>` : ''}
      <div class="card-actions">
        <div class="links">${links.join('')}</div>
        <div class="btns">
          <button class="btn ${fb==='read'?'done':''}" onclick="sendFeedback('${esc(p.id)}','read')">已读</button>
          <button class="btn ${p.is_seed?'done':''}" onclick="sendFeedback('${esc(p.id)}','seed')">标为 Seed</button>
          <button class="btn" onclick="sendFeedback('${esc(p.id)}','skip')">跳过</button>
        </div>
      </div>
    </div>`;
  }).join('');
}

async function sendFeedback(pid, action) {
  const res = await fetch(API + '/papers/' + encodeURIComponent(pid) + '/feedback', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({action}),
  }).then(r => r.json());
  if (res.ok) loadTriage();
}

async function loadLearnings() {
  const notes = await fetch(API + '/learnings').then(r => r.json());
  if (!notes.length) {
    document.getElementById('learnings-list').innerHTML = '<div class="empty">还没有宏观洞察记录。跑一次 daily_pipeline daily 或 brief 即可生成。</div>';
    return;
  }
  document.getElementById('learnings-list').innerHTML = notes.map(n => `
    <div class="card">
      <div class="meta-line"><span class="badge meta">${esc(n.type)}</span> · ${esc((n.created_at || '').slice(0, 16))}</div>
      <div class="note-body">${esc(n.content)}</div>
    </div>
  `).join('');
}

async function loadLibrary() {
  const qs = new URLSearchParams({limit: 60, include_paused: includePaused ? '1' : '0'});
  if (currentThreadId) qs.set('thread_id', currentThreadId);
  if (currentTopic) qs.set('topic', currentTopic);
  else if (currentPillar) qs.set('pillar', currentPillar);
  const items = await fetch(API + '/papers?' + qs).then(r => r.json());
  if (!items.length) {
    document.getElementById('library-list').innerHTML = '<div class="empty">无结果</div>';
    return;
  }
  document.getElementById('library-list').innerHTML = items.map(p => `
    <div class="card">
      <div class="card-top">
        <div class="card-title" onclick="openPaper('${esc(p.id)}')">${esc(p.title)}</div>
        <span class="badge meta">${p.score ?? '-'} / 5</span>
      </div>
      <div class="meta-line">${esc(p.primary_topic)} · ${esc(p.year || '')} · <code>${esc(p.id)}</code></div>
      <div class="reason">${esc(p.abstract || '')}</div>
    </div>
  `).join('');
}

async function doSearch() {
  const q = document.getElementById('searchInput').value.trim();
  const type = document.getElementById('searchType').value;
  if (!q) return loadLibrary();
  const results = await fetch(API + '/search?q=' + encodeURIComponent(q) + '&type=' + type).then(r => r.json());
  document.getElementById('library-list').innerHTML = results.length
    ? results.map(r => `<div class="card"><div class="card-title" onclick="openPaper('${esc(r.id)}')">${esc(r.title)}</div><div class="meta-line">${esc(r.id)}</div></div>`).join('')
    : '<div class="empty">无搜索结果</div>';
}

async function loadIdeas() {
  const ideas = await fetch(API + '/ideas').then(r => r.json());
  const cols = {backlog:'Backlog', investigating:'Investigating', validated:'Validated', active:'Active'};
  let html = '';
  for (const [key, label] of Object.entries(cols)) {
    const list = ideas.filter(i => i.status === key);
    html += `<div class="col"><h3>${label} (${list.length})</h3>` +
      (list.map(i => `<div class="idea-card"><b>P${i.priority} ${esc(i.title)}</b><div class="reason" style="margin-top:4px">${esc((i.description||'').slice(0,140))}</div></div>`).join('') || '<div class="empty" style="padding:10px">—</div>') +
      `</div>`;
  }
  document.getElementById('ideas-board').innerHTML = html;
}

async function runBrainstorm() {
  const res = await fetch(API + '/brainstorm', {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'}).then(r => r.json());
  alert(res.error ? ('失败: ' + res.error) : ('已生成 ' + ((res.ideas||[]).length) + ' 个新 Idea'));
  loadIdeas();
}

async function loadTags() {
  const qs = currentThreadId ? '?thread_id=' + encodeURIComponent(currentThreadId) : '';
  const data = await fetch(API + '/tags-stats' + qs).then(r => r.json());
  const block = (title, obj) => {
    const chips = Object.entries(obj || {}).slice(0, 30).map(([k,v]) => `<span class="tag-chip">${esc(k)} (${v})</span>`).join('');
    return `<div class="card"><h3 style="font-size:13px;margin-bottom:8px">${title}</h3>${chips || '<span class="meta-line">—</span>'}</div>`;
  };
  const authChips = (data.authors || []).slice(0, 25).map(a => `<span class="tag-chip">${esc(a.name)} (${a.count})</span>`).join('');
  document.getElementById('tags-panel').innerHTML =
    block('方法 (Methods)', data.tags.method) +
    block('模型 (Models)', data.tags.model) +
    block('数据集 (Datasets)', data.tags.dataset) +
    `<div class="card"><h3 style="font-size:13px;margin-bottom:8px">高频作者</h3>${authChips || '<span class="meta-line">—</span>'}</div>`;
}

async function openPaper(pid) {
  const d = await fetch(API + '/papers/' + encodeURIComponent(pid)).then(r => r.json());
  if (d.error) return;
  const p = d.paper;
  const m = p.metadata || {};
  const notesHtml = (d.notes || []).map(n => `<div class="card"><div class="meta-line">${esc(n.type)} · ${esc((n.created_at||'').slice(0,10))}</div><div class="note-body">${esc(n.content)}</div></div>`).join('');
  document.getElementById('modal-content').innerHTML = `
    <div style="display:flex;justify-content:space-between;gap:12px">
      <h2>${esc(p.title)}</h2>
      <button class="btn" onclick="closeModal()">关闭</button>
    </div>
    <div class="meta-line">${esc((p.authors||[]).slice(0,8).join(', '))} · ${esc(m.venue || m.s2_venue || '')} · ${esc((p.published_date||'').slice(0,10))}</div>
    ${m.learning ? `<div class="learning"><b>Learning：</b>${esc(m.learning)}</div>` : ''}
    ${m.why_read_or_skip ? `<div class="reason">${esc(m.why_read_or_skip)}</div>` : ''}
    <div class="card"><div class="note-body">${esc(p.abstract || '')}</div></div>
    ${notesHtml}
  `;
  document.getElementById('modal-bg').style.display = 'flex';
}

function closeModal() {
  document.getElementById('modal-bg').style.display = 'none';
}

init();
</script>
</body>
</html>"""


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Research Signal Cockpit Dashboard")
    parser.add_argument(
        "--host",
        default=os.environ.get("LRA_DASHBOARD_HOST", "127.0.0.1"),
        help="Bind address (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("LRA_DASHBOARD_PORT", "8080")),
        help="Bind port (default: 8080)",
    )
    args = parser.parse_args()
    print(f"Dashboard: http://{args.host}:{args.port}")
    print(f"DB: {DB_PATH}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
