"""Count/print regex hits in cached Google Patents pages (verification aid).
    python data/gold/scripts/gp_grep.py US9593164B2 "EM1|JNJ-?61186372|amivantamab"
"""
import gzip, re, sys
from pathlib import Path
from bs4 import BeautifulSoup
RAW = Path(__file__).resolve().parents[1] / "raw" / "patents"
num, pat = sys.argv[1], sys.argv[2]
html = gzip.decompress((RAW / f"{num}.html.gz").read_bytes()).decode("utf-8")
soup = BeautifulSoup(html, "lxml")
for sec in ("description", "claims", "abstract"):
    el = soup.find("section", attrs={"itemprop": sec})
    txt = re.sub(r"\s+", " ", el.get_text(" ")) if el else ""
    hits = [m for m in re.finditer(pat, txt, flags=re.I)]
    print(f"{num} [{sec}] {len(hits)} hits")
    for m in hits[:3]:
        print("   ...", txt[max(0, m.start()-120): m.end()+120])
