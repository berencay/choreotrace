"""Move names of the 100 choreographies, from the official AIST++ title list (choreo.xlsx).

  python -m src.choreo_names path/to/choreo.xlsx
      Checks the file against its SHA-256 in PROTOCOL.md §2 and writes splits/choreo_names.json.

Used only for the same-name sensitivity analysis (PROTOCOL.md §6). Reads the .xlsx with the
standard library (an .xlsx file is a zip of XML files), so no extra package is needed.
Names are compared after strip() and lower(): the file writes e.g. 'Tick' and 'Fouette'
with a capital letter.
"""
import hashlib
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "splits" / "choreo_names.json"
XLSX_SHA256 = "b55f8ddba18294985101cd8a6e9034a661a9acecd34060429e673f50ba596fe0"   # PROTOCOL.md §2
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def read_rows(path):
    """All rows of the first sheet as lists of strings (shared or inline strings, numbers)."""
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t")))
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.iter(f"{{{NS['m']}}}row"):
        cells = {}
        for c in row.findall("m:c", NS):
            col = re.match(r"[A-Z]+", c.get("r")).group()
            v = c.find("m:v", NS)
            if c.get("t") == "s":
                cells[col] = shared[int(v.text)]
            elif c.get("t") == "inlineStr":
                cells[col] = "".join(t.text or "" for t in c.iter(f"{{{NS['m']}}}t"))
            else:
                cells[col] = v.text if v is not None else ""
        rows.append([cells.get(k, "") for k in sorted(cells, key=lambda s: (len(s), s))])
    return rows


def names_from_xlsx(path):
    rows = read_rows(path)
    if [x.strip().upper() for x in rows[0][:3]] != ["GENRE", "CHOREOGRAPHY", "NAME"]:
        raise SystemExit(f"Unexpected header in {path}: {rows[0]}")
    names = {f"{g.strip()}_{c.strip()}": n for g, c, n in (r[:3] for r in rows[1:])}
    if len(names) != 100:
        raise SystemExit(f"Expected 100 choreographies, found {len(names)}.")
    return names


def norm(name):
    return name.strip().lower()


def shared_names(names):
    """Choreographies whose (normalised) name also occurs in another genre."""
    genres = {}
    for key, n in names.items():
        genres.setdefault(norm(n), set()).add(key.split("_")[0])
    return {key for key, n in names.items() if len(genres[norm(n)]) > 1}


def same_name_other_genre(a, b, names):
    """True if choreographies a and b ('gXX_chYY') have the same name and different genres."""
    return a.split("_")[0] != b.split("_")[0] and norm(names[a]) == norm(names[b])


def main():
    path = Path(sys.argv[1])
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != XLSX_SHA256:
        raise SystemExit(f"{path}: SHA-256 {sha} is not the one in PROTOCOL.md §2.")
    names = names_from_xlsx(path)
    OUT.write_text(json.dumps({"source": "choreo.xlsx (official AIST++ title list)",
                               "source_sha256": sha, "names": names}, indent=1, ensure_ascii=False))
    print(f"Saved {OUT.relative_to(ROOT)}: {len(names)} choreographies, "
          f"{len({norm(names[k]) for k in shared_names(names)})} names shared across genres")


if __name__ == "__main__":
    main()
