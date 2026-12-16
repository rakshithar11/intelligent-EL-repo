import sqlite3, os
from datetime import datetime

DB_PATH = os.path.join("database", "el.db")


def conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS projects(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            domain_auto TEXT,
            domain_override TEXT DEFAULT '',
            year TEXT DEFAULT '',
            team TEXT DEFAULT '',
            mentor TEXT DEFAULT '',
            filename TEXT UNIQUE,
            uploaded_by TEXT DEFAULT '',
            uploaded_at TEXT,
            status TEXT DEFAULT '',
            keywords TEXT DEFAULT '',
            comments TEXT DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS chunks(
            chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id INTEGER,
            text TEXT,
            section TEXT DEFAULT 'Body'
        );
        CREATE TABLE IF NOT EXISTS team_members(
            member_id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id INTEGER NOT NULL,
            member_number INTEGER NOT NULL,
            student_name TEXT NOT NULL,
            department TEXT NOT NULL,
            batch TEXT DEFAULT '',
            semester TEXT DEFAULT '',
            FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE,
            UNIQUE(project_id, member_number)
        );
        CREATE TABLE IF NOT EXISTS repository_keywords(
            keyword_key TEXT PRIMARY KEY,
            keyword_label TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS project_keywords(
            project_id INTEGER NOT NULL,
            keyword_key TEXT NOT NULL,
            PRIMARY KEY(project_id, keyword_key),
            FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE,
            FOREIGN KEY(keyword_key) REFERENCES repository_keywords(keyword_key)
        );
        """)
        # Migrate existing databases without deleting existing projects.
        chunk_columns = {r["name"] for r in c.execute("PRAGMA table_info(chunks)")}
        if "section" not in chunk_columns:
            c.execute("ALTER TABLE chunks ADD COLUMN section TEXT DEFAULT 'Body'")

        existing = {r["name"] for r in c.execute("PRAGMA table_info(projects)")}
        for column, definition in (
            ("status", "TEXT DEFAULT ''"),
            ("progress_status", "TEXT DEFAULT ''"),
            ("publication_status", "TEXT DEFAULT 'Not Yet Submitted'"),
            ("keywords", "TEXT DEFAULT ''"),
            ("comments", "TEXT DEFAULT ''"),
            ("mentor_department", "TEXT DEFAULT ''"),
            ("mentor_email", "TEXT DEFAULT ''"),
            ("mentor_contact", "TEXT DEFAULT ''"),
        ):
            if column not in existing:
                c.execute(f"ALTER TABLE projects ADD COLUMN {column} {definition}")

        member_columns = {r["name"] for r in c.execute("PRAGMA table_info(team_members)")}
        for column, definition in (
            ("batch", "TEXT DEFAULT ''"),
            ("semester", "TEXT DEFAULT ''"),
        ):
            if column not in member_columns:
                c.execute(f"ALTER TABLE team_members ADD COLUMN {column} {definition}")
        # Backfill new fields for projects already in the repository.
        c.execute(
            "UPDATE projects SET progress_status = CASE "
            "WHEN status = 'Proposed' THEN 'Ongoing' "
            "ELSE COALESCE(NULLIF(progress_status, ''), status) END "
            "WHERE progress_status IS NULL OR progress_status = ''"
        )
        c.execute(
            "UPDATE projects SET publication_status = 'Not Yet Submitted' "
            "WHERE publication_status IS NULL OR publication_status = ''"
        )
        # All repository project records belong to academic year 2026.
        c.execute("UPDATE projects SET year = '2026' WHERE year IS NULL OR TRIM(year) != '2026'")


# domain shown on the site: override if filled, else auto
DOMAIN_SQL = "COALESCE(NULLIF(domain_override,''), domain_auto)"


def add_project(title, domain_auto, year, filename, team="", mentor="",
                uploaded_by="", status="", keywords="", comments="",
                progress_status="", publication_status="Not Yet Submitted",
                mentor_department="", mentor_email="", mentor_contact=""):
    with conn() as c:
        cur = c.execute(
            "INSERT INTO projects(title,domain_auto,year,team,mentor,filename,"
            "uploaded_by,uploaded_at,status,progress_status,publication_status,keywords,comments,"
            "mentor_department,mentor_email,mentor_contact) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (title, domain_auto, year, team, mentor, filename, uploaded_by,
             datetime.now().strftime("%Y-%m-%d %H:%M"), status,
             progress_status or status, publication_status, keywords, comments,
             mentor_department, mentor_email, mentor_contact))
        return cur.lastrowid


def add_team_members(project_id, members):
    with conn() as c:
        c.execute("DELETE FROM team_members WHERE project_id=?", (project_id,))
        for number, member in enumerate(members, 1):
            c.execute(
                "INSERT INTO team_members(project_id,member_number,student_name,department,batch,semester) "
                "VALUES (?,?,?,?,?,?)",
                (project_id, number, member["name"].strip(), member["department"].strip(),
                 str(member.get("batch", "")).strip(), str(member.get("semester", "")).strip())
            )


def get_team_members(project_id):
    with conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT member_number, student_name, department, batch, semester FROM team_members "
            "WHERE project_id=? ORDER BY member_number", (project_id,)
        )]


def update_project(pid, **fields):
    allowed = {"title", "domain_override", "year", "team", "mentor",
               "status", "progress_status", "publication_status", "keywords", "comments"}
    fields = {k: v for k, v in fields.items() if k in allowed}
    if not fields:
        return
    sets = ", ".join(f"{k}=?" for k in fields)
    with conn() as c:
        c.execute(f"UPDATE projects SET {sets} WHERE id=?", (*fields.values(), pid))


def delete_project(pid):
    with conn() as c:
        ids = [r["chunk_id"] for r in c.execute(
            "SELECT chunk_id FROM chunks WHERE project_id=?", (pid,))]
        c.execute("DELETE FROM chunks WHERE project_id=?", (pid,))
        c.execute("DELETE FROM team_members WHERE project_id=?", (pid,))
        c.execute("DELETE FROM project_keywords WHERE project_id=?", (pid,))
        c.execute("DELETE FROM projects WHERE id=?", (pid,))
    return ids


def add_chunks(project_id, chunks):
    """Store chunks as strings or {text, section} records; return chunk IDs."""
    ids = []
    with conn() as c:
        for item in chunks:
            if isinstance(item, dict):
                text = item.get("text", "")
                section = item.get("section", "Body")
            else:
                text, section = str(item), "Body"
            if not text.strip():
                continue
            cur = c.execute(
                "INSERT INTO chunks(project_id,text,section) VALUES (?,?,?)",
                (project_id, text, section)
            )
            ids.append(cur.lastrowid)
    return ids


def replace_project_chunks(project_id, chunks):
    """Replace a project's searchable chunks during a controlled re-index."""
    with conn() as c:
        c.execute("DELETE FROM chunks WHERE project_id=?", (project_id,))
    return add_chunks(project_id, chunks)


def all_projects_with_files():
    with conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT id, title, filename FROM projects ORDER BY id"
        )]


def list_projects(domain=None, search=None):
    q = f"SELECT *, {DOMAIN_SQL} AS domain FROM projects WHERE 1=1"
    p = []
    if domain and domain != "All":
        q += f" AND {DOMAIN_SQL}=?"
        p.append(domain)
    if search:
        q += " AND (title LIKE ? OR team LIKE ? OR mentor LIKE ? OR keywords LIKE ?)"
        p += [f"%{search}%"] * 4
    q += " ORDER BY uploaded_at DESC"
    with conn() as c:
        return [dict(r) for r in c.execute(q, p)]


def get_project(pid):
    with conn() as c:
        r = c.execute(f"SELECT *, {DOMAIN_SQL} AS domain FROM projects WHERE id=?",
                      (pid,)).fetchone()
        return dict(r) if r else None


def get_chunks_by_ids(ids):
    if not ids:
        return []
    marks = ",".join("?" * len(ids))
    with conn() as c:
        return [dict(r) for r in c.execute(
            f"SELECT chunk_id, project_id, text, section FROM chunks WHERE chunk_id IN ({marks})", ids)]


def list_domains():
    with conn() as c:
        return [r[0] for r in c.execute(
            f"SELECT DISTINCT {DOMAIN_SQL} FROM projects ORDER BY 1") if r[0]]


def list_departments():
    with conn() as c:
        return [r[0] for r in c.execute(
            "SELECT DISTINCT TRIM(department) FROM team_members "
            "WHERE TRIM(department) != '' ORDER BY 1 COLLATE NOCASE"
        ) if r[0]]


def add_project_keywords(project_id, keywords):
    """Register only mentor-entered upload keywords and link them to this project."""
    with conn() as c:
        for raw in keywords or []:
            label = str(raw).strip()
            if not label:
                continue
            key = label.casefold()
            c.execute(
                "INSERT OR IGNORE INTO repository_keywords(keyword_key, keyword_label) "
                "VALUES (?, ?)", (key, label)
            )
            c.execute(
                "INSERT OR IGNORE INTO project_keywords(project_id, keyword_key) "
                "VALUES (?, ?)", (project_id, key)
            )


def list_keyword_counts():
    with conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT k.keyword_key, k.keyword_label, COUNT(pk.project_id) AS project_count "
            "FROM repository_keywords k LEFT JOIN project_keywords pk "
            "ON pk.keyword_key = k.keyword_key "
            "GROUP BY k.keyword_key, k.keyword_label "
            "ORDER BY project_count DESC, k.keyword_label COLLATE NOCASE"
        )]


def get_projects_by_keyword(keyword_key):
    with conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT p.*, COALESCE(NULLIF(p.domain_override,''), p.domain_auto) AS domain "
            "FROM projects p JOIN project_keywords pk ON pk.project_id = p.id "
            "WHERE pk.keyword_key = ? ORDER BY p.uploaded_at DESC",
            (keyword_key,)
        )]


def filename_exists(filename):
    with conn() as c:
        return c.execute("SELECT 1 FROM projects WHERE filename=?",
                         (filename,)).fetchone() is not None


if __name__ == "__main__":
    init_db()
    print("Database ready:", DB_PATH)
