"""Fetch the BibleTTS Asante Twi transcripts and test split, and run test T1 (count of ɛ, ɔ, digits, verse tags).

Real run (Colab):  python 04_src/01_get_data.py
  Streams the 15 GB archive from OpenSLR through tar and keeps only the files that match
  data.keep_patterns, so nothing large is stored. Writes the SHA-256 of the stream on the first fetch
  (OpenSLR publishes no checksum) and checks it on later fetches.
Demo run:          python 04_src/01_get_data.py   (mode: demo) uses synthetic transcripts.
Outputs: 05_experiments/logs/t1_counts.csv and 01_audit/t1_summary.md
The corpus is never committed or redistributed (licence CC BY-SA 4.0, fetched at run time).
"""
from __future__ import annotations

import fnmatch
import hashlib
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

from common import ROOT, done, is_demo, load_config, write_csv
from normalise import count_special, stripped

RAW = ROOT / "02_data" / "raw" / "bibletts_asante"
CHECKSUM = ROOT / "02_data" / "raw" / "asante-twi.tgz.sha256"


class HashingReader:
    def __init__(self, f):
        self.f, self.h, self.n = f, hashlib.sha256(), 0

    def read(self, size=-1):
        b = self.f.read(size)
        self.h.update(b)
        self.n += len(b)
        return b


def stream_extract(urls, patterns):
    last = None
    for url in urls:
        try:
            print(f"Streaming {url} (about 15 GB pass-through, only matching files are kept)")
            with urllib.request.urlopen(url, timeout=60) as resp:
                hr = HashingReader(resp)
                kept = 0
                with tarfile.open(fileobj=hr, mode="r|gz") as tar:
                    for m in tar:
                        if m.isfile() and any(fnmatch.fnmatch(m.name, p) for p in patterns):
                            safe = Path(m.name)
                            if safe.is_absolute() or ".." in safe.parts:
                                continue
                            out = RAW / safe
                            out.parent.mkdir(parents=True, exist_ok=True)
                            with tar.extractfile(m) as src, open(out, "wb") as dst:
                                dst.write(src.read())
                            kept += 1
                while hr.read(1 << 20):
                    pass
            return hr.h.hexdigest(), kept
        except Exception as e:  # try the next mirror
            last = e
            print(f"  failed: {e}. Trying the next mirror.")
    raise SystemExit(f"Could not fetch the corpus from any mirror. Last error: {last}. "
                     "Check the internet connection, or run this step in Colab.")


def demo_transcripts():
    rng = np.random.default_rng(7)
    words = ["onyankopɔn", "yɛ", "nkyɛn", "kristo", "nnipa", "asɛm", "ɔdɔ", "nokwasɛm", "paulo", "timoteo"]
    RAW.mkdir(parents=True, exist_ok=True)
    for i in range(30):
        full = " ".join(rng.choice(words, 10))
        text = stripped(full) + (" tc1" if i % 7 == 0 else "")     # the corpus form, as the split script leaves it
        (RAW / f"demo_{i:03d}.txt").write_text(text, encoding="utf-8")


def sfm_verses(zip_url: str, book_hint: str) -> dict:
    """Parse the Open.Bible SFM source text for one book, keeping full Twi spelling. NOT TESTED HERE."""
    import io
    import re
    import zipfile
    with urllib.request.urlopen(zip_url, timeout=60) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    name = next(n for n in z.namelist() if book_hint in n.upper() and n.upper().endswith(".SFM"))
    verses, chap, cur = {}, None, None
    for line in z.read(name).decode("utf-8").splitlines():
        parts = line.split(maxsplit=2)
        if not parts:
            continue
        if parts[0] == "\\c":
            chap = int(parts[1])
        elif parts[0] == "\\v" and chap is not None and len(parts) > 1:
            cur = (chap, int(re.sub(r"\D", "", parts[1]) or 0))
            verses[cur] = parts[2] if len(parts) > 2 else ""
        elif cur and not parts[0].startswith("\\"):
            verses[cur] += " " + line.strip()
    return {k: re.sub(r"\\\w+\*?", " ", v).strip() for k, v in verses.items()}


def build_colossians_jsonl(cfg):
    """Pair each test-split transcript with its audio and its full-spelling source verse. NOT TESTED HERE:
    the archive layout and file names are CHECK items on the first real run."""
    import json
    import re
    full = sfm_verses(cfg["data"]["source_text_url"], cfg["data"]["test_book_hint"])
    out = []
    for txt in sorted(RAW.rglob("*.txt")):
        if "/test/" not in str(txt).replace("\\", "/"):
            continue
        audio = next((txt.with_suffix(s) for s in (".flac", ".wav") if txt.with_suffix(s).exists()), None)
        nums = [int(n) for n in re.findall(r"\d+", txt.stem)]
        key = tuple(nums[-2:]) if len(nums) >= 2 else None
        if audio is None or key not in full:
            continue
        out.append({"verse_id": f"COL_{key[0]}_{key[1]}", "text_corpus": txt.read_text(encoding="utf-8").strip(),
                    "text_full": full[key], "ref_wav": str(audio.relative_to(ROOT))})
    p = ROOT / cfg["paths"]["colossians"]
    p.write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n", encoding="utf-8")
    print(f"Colossians test verses paired with full spelling: {len(out)} (test T2: compare with about 95)")


def main():
    cfg = load_config()
    if is_demo(cfg):
        demo_transcripts()
    else:
        urls = [cfg["data"]["openslr_url"]] + cfg["data"]["openslr_mirrors"]
        digest, kept = stream_extract(urls, cfg["data"]["keep_patterns"])
        if CHECKSUM.exists() and CHECKSUM.read_text().strip() != digest:
            raise SystemExit("The archive checksum differs from your first download. Stop and tell your supervisor.")
        CHECKSUM.write_text(digest + "\n")
        print(f"Kept {kept} files. SHA-256 {digest}")
        build_colossians_jsonl(cfg)

    rows = []
    for p in sorted(RAW.rglob("*.txt")):
        c = count_special(p.read_text(encoding="utf-8", errors="replace"))
        rows.append({"file": str(p.relative_to(RAW)), **c})
    if not rows:
        raise SystemExit("No transcripts found. Check data.keep_patterns in config.yaml against the archive layout.")
    write_csv(ROOT / cfg["paths"]["logs"] / "t1_counts.csv", rows)
    letters = sum(r["letters"] for r in rows)
    special = sum(r["eps_open_o"] for r in rows)
    share = 100 * special / max(1, letters)
    verdict = "P1 holds (ɛ and ɔ are missing)" if share < 0.1 else "P2 holds (ɛ and ɔ are present)"
    tag = "SYNTHETIC DEMO DATA - not a result. " if is_demo(cfg) else ""
    (ROOT / "01_audit" / "t1_summary.md").write_text(
        f"# Test T1\n\n{tag}Files: {len(rows)}. Letters: {letters}. ɛ and ɔ: {special} ({share:.3f}% of letters). "
        f"Digits: {sum(r['digits'] for r in rows)}. Verse tags: {sum(r['verse_tags'] for r in rows)}.\n\nVerdict rule "
        f"(fixed before the run): P1 if ɛ + ɔ < 0.1% of letters. Verdict: {verdict}.\n", encoding="utf-8")
    done(f"T1 counted {len(rows)} transcript files. {verdict}", "python 04_src/02_check_sentence_set.py")


if __name__ == "__main__":
    main()
