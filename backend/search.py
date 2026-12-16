import os, re, sys, math
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
from database import db
from ml import ingest

STOP = {
    "the", "and", "for", "using", "with", "from", "that", "this", "are",
    "how", "what", "into", "about", "based", "study", "its", "can",
    "project", "system", "development", "design", "analysis"
}
MIN_SEMANTIC_SCORE = 0.32
BM25_K1 = 1.5
BM25_B = 0.75


def _tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
            if len(w) > 2 and w not in STOP]


def dom_ok(project, domain):
    if not domain or domain == "All":
        return True
    return domain.lower() in (project.get("domain") or "").lower()


def _package(pid, score, snippet, section="Body", reasons=None):
    project = db.get_project(pid)
    if not project:
        return None
    project["score"] = round(float(score), 4)
    project["snippet"] = (snippet or "")[:300] + ("..." if len(snippet or "") > 300 else "")
    project["match_section"] = section
    project["match_reason"] = reasons or []
    return project


def _all_chunks():
    with db.conn() as conn:
        return [dict(row) for row in conn.execute(
            "SELECT chunk_id, project_id, text, section FROM chunks"
        )]


def _section_weight(section):
    return ingest.SECTION_WEIGHTS.get(section or "Body", 1.0)


def _bm25_scores(query, chunks):
    query_terms = list(dict.fromkeys(_tokens(query)))
    if not query_terms or not chunks:
        return {}, query_terms

    documents = [_tokens(chunk["text"]) for chunk in chunks]
    lengths = [len(doc) for doc in documents]
    avg_len = sum(lengths) / max(1, len(lengths))
    doc_freq = {}
    for term in query_terms:
        doc_freq[term] = sum(1 for doc in documents if term in set(doc))

    total_docs = len(documents)
    scores = {}
    for chunk, terms, length in zip(chunks, documents, lengths):
        tf = {}
        for term in terms:
            tf[term] = tf.get(term, 0) + 1
        score = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if not freq:
                continue
            df = doc_freq[term]
            idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
            denom = freq + BM25_K1 * (1 - BM25_B + BM25_B * length / max(avg_len, 1))
            score += idf * (freq * (BM25_K1 + 1)) / denom
        scores[chunk["chunk_id"]] = score * _section_weight(chunk.get("section"))
    return scores, query_terms


def keyword_search(query, k=5, domain=None):
    chunks = _all_chunks()
    scores, terms = _bm25_scores(query, chunks)
    if not terms:
        return []

    # Score each project from its strongest coherent passage, not the sum
    # of scattered one-word matches across unrelated chunks.
    per_project = defaultdict(list)
    for chunk in chunks:
        score = scores.get(chunk["chunk_id"], 0.0)
        if score <= 0:
            continue
        present = set(_tokens(chunk["text"]))
        coverage = len(set(terms) & present) / len(terms)
        per_project[chunk["project_id"]].append(
            (score, coverage, chunk["text"], chunk.get("section", "Body"))
        )

    ranked = []
    for project in db.list_projects():
        if not dom_ok(project, domain):
            continue
        passages = per_project.get(project["id"], [])
        passages.sort(key=lambda item: item[0] * (0.65 + 0.35 * item[1]), reverse=True)
        best = passages[0] if passages else None

        metadata = " ".join([
            project.get("title") or "",
            project.get("domain") or "",
            project.get("keywords") or ""
        ])
        metadata_terms = set(_tokens(metadata))
        metadata_coverage = len(set(terms) & metadata_terms) / len(terms)

        # Require the query concept to occur together in at least one
        # research passage or be strongly represented in project metadata.
        body_coverage = best[1] if best else 0.0
        if len(terms) >= 2 and max(body_coverage, metadata_coverage) < 0.5:
            continue
        if not best and metadata_coverage < 0.5:
            continue

        body_score = best[0] * (0.65 + 0.35 * body_coverage) if best else 0.0
        # A second supporting passage helps, but cannot dominate the best match.
        support_score = passages[1][0] if len(passages) > 1 else 0.0
        phrase_boost = 1.5 if " ".join(terms) in metadata.lower() else 0.0
        score = body_score + 0.15 * support_score + 2.0 * metadata_coverage + phrase_boost

        if best:
            snippet, section = best[2], best[3]
        else:
            snippet, section = metadata, "Project metadata"
        ranked.append((score, project["id"], snippet, section, max(body_coverage, metadata_coverage)))

    ranked.sort(key=lambda item: item[0], reverse=True)
    results = []
    for score, pid, snippet, section, coverage in ranked[:k]:
        reasons = [f"Strongest match in {section}", f"Concept term coverage: {coverage:.0%}"]
        result = _package(pid, score, snippet, section, reasons)
        if result:
            results.append(result)
    return results

def semantic_search(query, k=5, domain=None):
    chunks = _all_chunks()
    if not chunks:
        return []
    query_vector = ingest.model().encode([query], normalize_embeddings=True)
    index = ingest.get_index()
    if index.ntotal == 0:
        return []
    similarities, ids = index.search(
        np.asarray(query_vector, dtype="float32"), min(index.ntotal, 300)
    )
    chunk_map = {chunk["chunk_id"]: chunk for chunk in db.get_chunks_by_ids(
        [int(cid) for cid in ids[0] if cid != -1]
    )}

    per_project = defaultdict(list)
    for similarity, cid in zip(similarities[0], ids[0]):
        if cid == -1 or float(similarity) < MIN_SEMANTIC_SCORE:
            continue
        chunk = chunk_map.get(int(cid))
        if not chunk:
            continue
        weighted = float(similarity) * _section_weight(chunk.get("section"))
        per_project[chunk["project_id"]].append(
            (weighted, float(similarity), chunk["text"], chunk.get("section", "Body"))
        )

    results = []
    for pid, matches in per_project.items():
        matches.sort(key=lambda item: item[0], reverse=True)
        top_matches = matches[:3]
        # Rank a project using several strong passages, not only its single best word match.
        score = 0.65 * top_matches[0][1] + 0.35 * (
            sum(item[1] for item in top_matches) / len(top_matches)
        )
        if score < MIN_SEMANTIC_SCORE:
            continue
        project = db.get_project(pid)
        if not project or not dom_ok(project, domain):
            continue
        best = top_matches[0]
        reasons = [f"Semantically related to {best[3]}"]
        if len(top_matches) > 1:
            reasons.append(f"Supported by {len(top_matches)} relevant passages")
        result = _package(pid, score, best[2], best[3], reasons)
        if result:
            results.append(result)

    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:k]


def search(query, k=5, domain=None, mode="hybrid"):
    if not (query or "").strip():
        return []
    if mode == "semantic":
        return semantic_search(query, k, domain)
    if mode == "keyword":
        return keyword_search(query, k, domain)

    semantic = semantic_search(query, 30, domain)
    keyword = keyword_search(query, 30, domain)
    fused = {}
    details = {}
    for source, results in (("semantic", semantic), ("keyword", keyword)):
        for rank, project in enumerate(results, 1):
            pid = project["id"]
            fused[pid] = fused.get(pid, 0.0) + 1.0 / (60 + rank)
            details.setdefault(pid, project)
    ordered = sorted(fused, key=fused.get, reverse=True)[:k]
    output = []
    for pid in ordered:
        project = details[pid]
        project["score"] = round(fused[pid], 4)
        project["match_reason"] = list(dict.fromkeys(
            project.get("match_reason", []) + ["Ranked using keyword and semantic retrieval"]
        ))
        output.append(project)
    return output


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "hydrogen fuel in internal combustion engines"
    for result in search(query):
        print(f"{result['score']:.3f} | {result['domain']} | {result['title'][:60]} | {result.get('match_section')}")
