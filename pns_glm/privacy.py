"""Guard against committing or pushing participant data (`python -m pns_glm.cli check-private`).

Blocks:
* files in data / result folders or with data extensions (pulse files, subject information, results, decks, zips);
* local files that are not versioned on purpose (config.local.yaml, RESULTS_local.md, slides.local.yaml);
* text that contains a real subject ID (the names of the subject folders under paths.data_root / impulse_dir,
  read from config.local.yaml on this machine), a personal Windows path (C:/Users/<name>) or an e-mail address
  (GitHub noreply addresses excepted).

Modes: staged files (pre-commit hook), the commits not yet on the remote (pre-push hook), or every tracked file.
The hooks live in `.githooks/`; enable them once with `git config core.hooksPath .githooks`.
"""
from __future__ import annotations

import fnmatch
import re
import subprocess
from pathlib import Path

BLOCKED_PATHS = ["outputs/*", "simulations/*", "external/*", "pns_data/*", "*/pns_data/*", "Impulse_meas/*",
                 "*/Impulse_meas/*", "config.local.yaml", "RESULTS_local.md", "slides.local.yaml", "*.local.yaml"]
BLOCKED_EXT = {".xlsx", ".xls", ".mat", ".fig", ".pptx", ".ppt", ".zip", ".pdf", ".png", ".jpg", ".jpeg", ".svg",
               ".html", ".csv", ".parquet", ".pkl", ".npy", ".npz", ".h5"}
ALLOWED = ["tests/*.py", "tests/data/*.csv"]      # fictitious test data only
TEXT_EXT = {".py", ".md", ".txt", ".yaml", ".yml", ".cfg", ".toml", ".ini", ".json", ".bat", ".sh", ".ps1", ".csv",
            ".gitignore", ""}
LOCAL_PATH = re.compile(r"[A-Za-z]:[\\/]{1,2}Users[\\/]{1,2}(?!<|\.\.\.|name|you|USER)[\w.\-]+", re.I)
EMAIL = re.compile(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+")
EMAIL_OK = re.compile(r"(noreply|no-reply)@|@example\.|@users\.noreply\.github\.com", re.I)


def _git(root: Path, *args) -> str:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8",
                          errors="replace").stdout


def subject_ids(cfg_path: str | Path | None = None) -> set:
    """Real subject IDs on this machine: folder names under data_root / impulse_dir (empty if not found)."""
    try:
        from .config import load_config
        cfg = load_config(cfg_path)
        d = Path(cfg.data_root) / cfg.impulse_dir
        return {p.name for p in d.iterdir() if p.is_dir() and len(p.name) >= 4} if d.is_dir() else set()
    except Exception:
        return set()


def path_problem(path: str) -> str | None:
    p = path.replace("\\", "/")
    if any(fnmatch.fnmatch(p, a) for a in ALLOWED):
        return None
    for pat in BLOCKED_PATHS:
        if fnmatch.fnmatch(p, pat):
            return f"data / local file ({pat})"
    ext = Path(p).suffix.lower()
    if ext in BLOCKED_EXT:
        return f"data or result file ({ext})"
    return None


def text_problems(text: str, ids) -> list:
    out = []
    for s in sorted(ids):
        if re.search(rf"(?<![\w]){re.escape(s)}(?![\w])", text):
            out.append(f"subject ID {s}")
    m = LOCAL_PATH.search(text)
    if m:
        out.append(f"personal path {m.group(0)}")
    for m in EMAIL.finditer(text):
        if not EMAIL_OK.search(m.group(0)):
            out.append(f"e-mail address {m.group(0)}")
            break
    return out


def check(root: str | Path = ".", mode: str = "staged", remote: str = "origin", cfg_path=None) -> list:
    """[(file, problem)]: `mode` = staged | push (commits not on the remote) | all (tracked files)."""
    root = Path(root)
    ids = subject_ids(cfg_path or (root / "config.yaml"))
    if mode == "staged":
        files = _git(root, "diff", "--cached", "--name-only", "--diff-filter=ACMR").split()
        show = lambda f: _git(root, "show", f":{f}")
    elif mode == "push":
        base = _git(root, "merge-base", "HEAD", f"{remote}/main").strip() or _git(root, "rev-list",
                                                                                  "--max-parents=0", "HEAD").split()[0]
        files = sorted(set(_git(root, "log", "--name-only", "--format=", f"{base}..HEAD").split()))
        files = [f for f in files if _git(root, "cat-file", "-t", f"HEAD:{f}").strip()]   # still in HEAD
        show = lambda f: _git(root, "show", f"HEAD:{f}")
    else:
        files = _git(root, "ls-files").split()
        show = lambda f: (root / f).read_text(encoding="utf-8", errors="replace")
    probs = []
    for f in files:
        p = path_problem(f)
        if p:
            probs.append((f, p))
            continue
        if Path(f).suffix.lower() in TEXT_EXT:
            for t in text_problems(show(f), ids):
                probs.append((f, t))
    if mode == "push":                                   # also the commit messages
        msgs = _git(root, "log", "--format=%B", f"{base}..HEAD")
        probs += [("commit messages", t) for t in text_problems(msgs, ids)]
    return probs


def main(mode="staged", root=".") -> int:
    probs = check(root, mode)
    if not probs:
        print(f"check-private ({mode}): no participant data found")
        return 0
    print(f"check-private ({mode}): BLOCKED, participant data or private information:")
    for f, p in probs:
        print(f"  {f}: {p}")
    print("Remove them (git restore --staged <file>, or edit the text) and try again.")
    return 1
