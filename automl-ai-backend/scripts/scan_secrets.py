"""
Looks for credentials in the tracked files and in git history. Reports the kind, file and commit of each
match and never the matched text. A heuristic scan: finding nothing does not prove there is nothing.

    python scripts/scan_secrets.py            # this repository: tracked files and history
    python scripts/scan_secrets.py <folder>   # every file under a folder
"""
import re
import subprocess
import sys
from pathlib import Path

PATTERNS = {
    "Groq key": r"gsk_[A-Za-z0-9]{30,}",
    "OpenAI-style key": r"\bsk-[A-Za-z0-9_\-]{30,}",
    "AWS access key": r"\bAKIA[0-9A-Z]{16}\b",
    "Google API key": r"\bAIza[0-9A-Za-z_\-]{35}\b",
    "GitHub token": r"\bgh[pousr]_[A-Za-z0-9]{36,}\b",
    "Hugging Face token": r"\bhf_[A-Za-z0-9]{30,}\b",
    "Render key": r"\brnd_[A-Za-z0-9]{20,}\b",
    "private key block": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "MongoDB URI with password": r"mongodb(\+srv)?://[^\s:/\"'<>]+:[^\s@\"'<>]+@",
    "JSON web token": r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}",
    # No open-ended prefix before the keyword: that makes long lines take quadratic time.
    "assigned secret": r"(?i)(API_KEY|SECRET|TOKEN|PASSWORD|CLIENT_ID)\b[\"']?\s*[=:]\s*[\"']?[A-Za-z0-9_\-]{20,}",
}
COMPILED = {name: re.compile(pattern) for name, pattern in PATTERNS.items()}
PLACEHOLDER = re.compile(r"(?i)(your|example|placeholder|changeme|xxxx|<|\$\{\{|user:pass|username:password)")


def matches(line: str):
    for name, pattern in COMPILED.items():
        found = pattern.search(line)
        if found and not PLACEHOLDER.search(found.group(0)):
            yield name


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, errors="replace", check=True).stdout


def scan_files(paths) -> set:
    out = set()
    for path in paths:
        try:
            text = Path(path).read_text(errors="replace")
        except OSError:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            out.update((name, str(path), number) for name in matches(line))
    return out


def scan_history() -> set:
    out, commit, path = set(), "", ""
    for line in git("log", "--all", "-p", "--no-color", "--unified=0").splitlines():
        if line.startswith("commit "):
            commit = line.split()[1][:10]
        elif line.startswith("+++ "):
            path = line[6:]
        elif line.startswith(("+", "-")):
            out.update((name, path, commit) for name in matches(line[1:]))
    return out


def main() -> int:
    if len(sys.argv) > 1:
        root = Path(sys.argv[1])
        found = scan_files(p for p in root.rglob("*") if p.is_file())
        print(f"Scanned {sum(1 for p in root.rglob('*') if p.is_file())} files under {root.name}.")
        history = set()
    else:
        files = git("ls-files", "--cached", "--others", "--exclude-standard").splitlines()
        found = scan_files(files)
        print(f"Scanned {len(files)} tracked and new files, and {git('rev-list', '--all', '--count').strip()} commits.")
        history = scan_history()
    for name, path, line in sorted(found):
        print(f"  file    {name}: {path}:{line}")
    for name, path, commit in sorted(history):
        print(f"  history {name}: {path} (commit {commit})")
    print(f"{len(found)} matches in files, {len(history)} in history.")
    return 1 if found or history else 0


if __name__ == "__main__":
    sys.exit(main())
