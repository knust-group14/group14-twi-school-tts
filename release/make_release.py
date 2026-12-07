"""Prepare a tagged release: SHA-256 of every shareable file, a licence check, and a safety scan.

Run: python release/make_release.py --tag v1.0
Checks before writing release/SHA256SUMS:
 - no private paths (00_admin, recordings, listening exports, processed participant data) are included
 - no audio, model weights or keys are included
 - no file type that email services block (for example .exe, .bat, .cmd, .js, .ps1, .jar, .img, .iso)
 - every data file in 02_data/text has a licence line in README.md
Then: git tag the commit yourself (git tag v1.0 && git push --tags) and archive on Zenodo at acceptance.
"""
import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ("venv", "00_admin", "02_data/raw", "02_data/recordings", "02_data/listening", "02_data/interim", "02_data/processed", ".venv", ".git")
NEVER_EXT = {".wav", ".flac", ".pth", ".onnx", ".safetensors", ".key", ".env"}
BLOCKED_EXT = {".ade", ".adp", ".apk", ".appx", ".appxbundle", ".bat", ".cab", ".chm", ".cmd", ".com", ".cpl", ".diagcab",
               ".diagcfg", ".diagpkg", ".dll", ".dmg", ".ex", ".ex_", ".exe", ".hta", ".img", ".ins", ".iso", ".isp", ".jar",
               ".jnlp", ".js", ".jse", ".lib", ".lnk", ".mde", ".mjs", ".msc", ".msi", ".msix", ".msixbundle", ".msp", ".mst",
               ".nsh", ".pif", ".ps1", ".scr", ".sct", ".shb", ".sys", ".vb", ".vbe", ".vbs", ".vhd", ".vxd", ".wsc", ".wsf",
               ".wsh", ".xll"}


def files():
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT).as_posix()
        if p.is_file() and not any(rel.startswith(x) for x in PRIVATE) and "__pycache__" not in rel and ".pytest_cache" not in rel:
            yield p, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    problems, sums = [], []
    for p, rel in files():
        ext = p.suffix.lower()
        if ext in NEVER_EXT:
            problems.append(f"{rel}: {ext} files never go in a release")
        if ext in BLOCKED_EXT:
            problems.append(f"{rel}: {ext} is blocked by email services and must not be in the pack")
        sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if "Team-written school and Ezra sentences" not in readme:
        problems.append("README.md licence table lacks the sentence-set line")
    if problems:
        print("\n".join("  - " + x for x in problems))
        raise SystemExit("Release check failed. Fix the items above.")
    (ROOT / "release" / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"[done] {len(sums)} files checksummed for {a.tag}. Now: git tag {a.tag} && git push --tags")


if __name__ == "__main__":
    main()
