"""
Build the things table (projects and all their names) from the file list + README/package.json/<title>/
.git/config/.sln + data/names.json (taught names).
    python things_build.py            # build, then print a sample
    python things_build.py <words>    # build, then look the words up
"""
import sys

from pom.things import build

if __name__ == "__main__":
    con = build()
    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:])
        toks = [t for t in q.replace('"', " ").split() if len(t) > 1]
        fq = " OR ".join(f'"{t}"*' for t in toks)
        rows = con.execute("SELECT t.id, t.label, t.root, t.descr, bm25(things_fts) FROM things_fts "
                           "JOIN things t ON t.id = things_fts.rowid WHERE things_fts MATCH ? "
                           "ORDER BY bm25(things_fts) LIMIT 10", (fq,)).fetchall()
        for r in rows:
            print(f"{r[4]:7.2f}  {r[1]}  |  {r[2]}  |  {(r[3] or '')[:80]}")
    else:
        for tid, label, root, n, src in con.execute(
                "SELECT id, label, root, files, source FROM things ORDER BY files DESC LIMIT 40"):
            names = [r[0] for r in con.execute("SELECT name FROM thing_names WHERE thing_id=?", (tid,))]
            print(f"{n:>7}  {label[:30]:30}  {root}  [{', '.join(names)[:90]}]")
