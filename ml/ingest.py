import os, re, sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import pymupdf as fitz
import docx
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from database import db

RAW = "documents/raw"
INDEX = "database/index.faiss"
CHUNK_WORDS, OVERLAP = 350, 60

DOMAINS = {
    "AI / Machine Learning": "machine learning deep learning neural network model training dataset prediction algorithm",
    "Healthcare / Biomedical": "medical patient cancer clinical diagnosis detection radiology health screening",
    "Energy & Sustainability": "energy efficiency value stream mapping sustainability green manufacturing emissions environmental performance",
    "Manufacturing & Production": "CNC machining manufacturing process production tooling ergonomics assembly workstation",
    "Automotive & Thermal": "engine combustion hydrogen fuel storage vehicle thermal heat transfer",
    "Logistics & Operations": "logistics supply chain scheduling project time cost trade-off resilience optimization",
    "Software & Web Platforms": "web application platform software users mobile app database interface exchange",
    "Aerospace": "aircraft aerodynamics flight wing propulsion structures",
    "Electronics & IoT": "sensor IoT embedded circuit microcontroller wireless automation",
    "Materials": "material alloy composite coating strength microstructure corrosion",
}

_model = None
_dvec = None
_index = None

REFERENCE_HEADINGS = {
    "references", "reference", "bibliography", "works cited",
    "literature cited", "references and bibliography",
    "list of references", "references cited"
}
SECTION_ALIASES = {
    "abstract": "Abstract",
    "introduction": "Introduction",
    "background": "Introduction",
    "literature review": "Literature Review",
    "related work": "Literature Review",
    "review of literature": "Literature Review",
    "methodology": "Methodology",
    "materials and methods": "Methodology",
    "methods": "Methodology",
    "proposed methodology": "Methodology",
    "proposed system": "Methodology",
    "system design": "Methodology",
    "implementation": "Methodology",
    "results": "Results",
    "results and discussion": "Results",
    "discussion": "Results",
    "conclusion": "Conclusion",
    "conclusions": "Conclusion",
    "future scope": "Conclusion",
    "future work": "Conclusion",
    "acknowledgment": "Body",
    "acknowledgements": "Body",
    "acknowledgments": "Body",
}
SECTION_WEIGHTS = {
    "Title": 3.0, "Abstract": 2.8, "Keywords": 2.5,
    "Introduction": 1.35, "Methodology": 1.4,
    "Results": 1.45, "Conclusion": 1.5,
    "Literature Review": 0.8, "Body": 1.0
}


def model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def domain_vectors():
    global _dvec
    if _dvec is None:
        _dvec = model().encode(list(DOMAINS.values()), normalize_embeddings=True)
    return _dvec


def get_index():
    global _index
    if _index is None:
        if os.path.exists(INDEX):
            _index = faiss.read_index(INDEX)
        else:
            _index = faiss.IndexIDMap(faiss.IndexFlatIP(384))
    return _index


def save_index():
    os.makedirs(os.path.dirname(INDEX), exist_ok=True)
    faiss.write_index(get_index(), INDEX)


def _normal_heading(line):
    line = re.sub(r"^\s*(?:\d+(?:\.\d+)*[.)]?\s+|[IVXLC]+\.\s+)", "", line)
    line = re.sub(r"[\s:.\-]+$", "", line.strip().lower())
    return re.sub(r"\s+", " ", line)


def _extract_lines(path):
    if path.lower().endswith(".pdf"):
        doc = fitz.open(path)
        try:
            return [line.strip() for page in doc for line in page.get_text("text").splitlines()
                    if line.strip()]
        finally:
            doc.close()
    document = docx.Document(path)
    return [p.text.strip() for p in document.paragraphs if p.text.strip()]


def read_sections(path):
    """Extract research sections and stop before a detected bibliography."""
    lines = _extract_lines(path)
    sections = []
    current = "Body"
    buffer = []
    seen_heading = False

    def flush():
        value = re.sub(r"\s+", " ", " ".join(buffer)).strip()
        if value:
            sections.append({"section": current, "text": value})

    for line in lines:
        heading = _normal_heading(line)
        if heading in REFERENCE_HEADINGS:
            flush()
            break
        if heading in SECTION_ALIASES:
            flush()
            current = SECTION_ALIASES[heading]
            buffer = []
            seen_heading = True
            continue

        # Also detect common numbered headings such as "1 INTRODUCTION".
        if len(line) < 90 and re.match(r"^\s*\d+(?:\.\d+)*\.?\s+[A-Z][A-Z\s&/-]{2,}$", line):
            candidate = _normal_heading(line)
            if candidate in SECTION_ALIASES:
                flush()
                current = SECTION_ALIASES[candidate]
                buffer = []
                seen_heading = True
                continue
        buffer.append(line)

    flush()

    # If no recognizable structure exists, preserve the document body.
    # Reference headings still terminate extraction even in unstructured files.
    if not sections:
        text = re.sub(r"\s+", " ", " ".join(lines)).strip()
        if text:
            sections = [{"section": "Body", "text": text}]
    return sections


def read_text(path):
    return " ".join(part["text"] for part in read_sections(path))


def make_chunks(sections):
    chunks = []
    step = CHUNK_WORDS - OVERLAP
    for part in sections:
        words = part["text"].split()
        for start in range(0, len(words), step):
            piece = " ".join(words[start:start + CHUNK_WORDS]).strip()
            if piece:
                chunks.append({"section": part["section"], "text": piece})
    return chunks


def classify(text):
    sample = text[:6000]
    parts = [sample[i:i + 800] for i in range(0, len(sample), 800)] or [""]
    v = model().encode(parts, normalize_embeddings=True).mean(axis=0)
    return list(DOMAINS)[int(np.argmax(domain_vectors() @ v))]


def guess_year(text):
    ys = [int(y) for y in re.findall(r"\b(20[0-2]\d)\b", text[:3000])]
    ys = [y for y in ys if y <= 2026]
    return str(Counter(ys).most_common(1)[0][0]) if ys else ""


def _build_vectors(chunks):
    texts = [c["text"] for c in chunks]
    return model().encode(texts, batch_size=32, normalize_embeddings=True)


def add_document(filename, file_bytes=None, uploaded_by="", team="", mentor="",
                 year="", domain_override="", status="", keywords=None,
                 comments="", team_members=None, progress_status="",
                 publication_status="Not Yet Submitted", mentor_department="",
                 mentor_email="", mentor_contact=""):
    """Extract, classify and index research content while excluding bibliography sections."""
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, filename)

    if db.filename_exists(filename):
        return False, f"'{filename}' already exists."
    if file_bytes is not None:
        with open(path, "wb") as f:
            f.write(file_bytes)

    sections = read_sections(path)
    chunks = make_chunks(sections)
    searchable_text = " ".join(c["text"] for c in chunks)
    if not chunks:
        if file_bytes is not None and os.path.exists(path):
            os.remove(path)
        return False, f"No readable research text in '{filename}' (scanned file?)."

    pid = db.add_project(
        title=os.path.splitext(filename)[0],
        domain_auto=classify(searchable_text),
        year=year or guess_year(searchable_text),
        filename=filename, team=team, mentor=mentor, uploaded_by=uploaded_by,
        status=progress_status or status,
        progress_status=progress_status or status,
        publication_status=publication_status,
        keywords=", ".join(keywords or []), comments=comments,
        mentor_department=mentor_department, mentor_email=mentor_email,
        mentor_contact=mentor_contact)
    if team_members:
        db.add_team_members(pid, team_members)
    db.add_project_keywords(pid, keywords or [])
    if domain_override:
        db.update_project(pid, domain_override=domain_override)

    ids = db.add_chunks(pid, chunks)
    vectors = _build_vectors(chunks)
    get_index().add_with_ids(np.asarray(vectors, dtype="float32"),
                             np.asarray(ids, dtype="int64"))
    save_index()
    return True, f"Added '{filename}' ({len(chunks)} research-content chunks; references excluded)."


def rebuild_search_index():
    """Re-extract all stored project files and rebuild SQLite chunks and FAISS index."""
    global _index
    os.makedirs(RAW, exist_ok=True)
    rebuilt = 0
    missing = []
    new_index = faiss.IndexIDMap(faiss.IndexFlatIP(384))

    for project in db.all_projects_with_files():
        path = os.path.join(RAW, project["filename"] or "")
        if not os.path.isfile(path):
            missing.append(project["filename"])
            db.replace_project_chunks(project["id"], [])
            continue
        sections = read_sections(path)
        chunks = make_chunks(sections)
        if not chunks:
            missing.append(project["filename"])
            db.replace_project_chunks(project["id"], [])
            continue
        ids = db.replace_project_chunks(project["id"], chunks)
        vectors = _build_vectors(chunks)
        new_index.add_with_ids(np.asarray(vectors, dtype="float32"),
                               np.asarray(ids, dtype="int64"))
        rebuilt += 1

    _index = new_index
    save_index()
    return {"rebuilt_projects": rebuilt, "missing_or_unreadable": missing,
            "indexed_chunks": int(new_index.ntotal)}


def remove_document(pid, delete_file=True):
    p = db.get_project(pid)
    if not p:
        return False
    ids = db.delete_project(pid)
    if ids:
        get_index().remove_ids(np.array(ids, dtype="int64"))
        save_index()
    if delete_file:
        fp = os.path.join(RAW, p["filename"])
        if os.path.exists(fp):
            os.remove(fp)
    return True


def load_existing_folder():
    """Adds every file in documents/raw that is not yet in the database."""
    os.makedirs(RAW, exist_ok=True)
    for filename in sorted(os.listdir(RAW)):
        if filename.lower().endswith((".pdf", ".docx")) and not db.filename_exists(filename):
            print("Processing:", filename)
            ok, message = add_document(filename)
            print(" ", message)


if __name__ == "__main__":
    db.init_db()
    if "--rebuild-index" in sys.argv:
        print(rebuild_search_index())
    else:
        load_existing_folder()
        print("Total projects in database:", len(db.list_projects()))
