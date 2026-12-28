"""Review tracked publication inputs. Report locations and categories only.

Run from a clean release checkout with the last public commit and target
version. Review output privately, including intentional localization.
Supply an independently reviewed JSON mapping of relative license paths to
SHA-256 digests. Run verify_release.py on the corresponding asset manifest.
"""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

IDENTITY = "shinKatana0 <shinKatana0@users.noreply.github.com>"
SCRIPT = re.compile(r"[\u0400-\u052f\u1c80-\u1c8f\u2de0-\u2dff\ua640-\ua69f\ufe2e\ufe2f\U0001e030-\U0001e08f]")
PRIVATE = re.compile(r"(?i)(?:[a-z]:[\\/]+(?:users|repo)[\\/]|/home/[^/ ]+/|\\\\[^\\\s]+\\users\\)")
KEY = re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |ENCRYPTED )?PRIVATE KEY|(?:gh[pousr]_|github_pat_)[\w-]{30,}|AKIA[A-Z0-9]{16}")
LINK = re.compile(r'!?\[[^\]\n]*\]\(([^)\n ]+)|<img\b[^>]*\bsrc="([^"]+)"')


def git(*args):
    return subprocess.check_output(["git", *args]).decode("utf8")


def inspect_text(line, identities):
    if KEY.search(line):
        yield "credential"
    if PRIVATE.search(line) or any(name.casefold() in line.casefold() for name in identities if name.strip()):
        yield "privacy"
    if SCRIPT.search(line):
        yield "language"


def review(base, version, licenses, identities):
    root = Path.cwd()
    if git("status", "--porcelain"):
        yield "checkout", 0, "dirty"
    if git("rev-parse", "--is-shallow-repository").strip() != "false":
        yield "checkout", 0, "shallow"
    git("merge-base", "--is-ancestor", base, "HEAD")
    for oid in git("rev-list", base + "..HEAD").splitlines():
        author, committer, message = git("show", "-s", "--format=%an <%ae>%n%cn <%ce>%n%B", oid).split("\n", 2)
        if author != IDENTITY or committer != IDENTITY:
            yield oid, 0, "identity"
        for issue in inspect_text(message, identities):
            yield oid, 0, issue
    names = set(git("ls-files", "-z").strip("\0").split("\0"))
    if not licenses or "LICENSE" not in licenses:
        yield "LICENSE", 0, "inventory"
    for name, digest in licenses.items():
        if name not in names or hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            yield name, 0, "license"
    counts = set()
    for name in sorted(names):
        path = Path(name)
        if path.is_symlink():
            yield name, 0, "link"
            continue
        if not path.is_file():
            yield name, 0, "missing"
            continue
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".gif", ".webp"}:
            from PIL import Image
            with Image.open(path) as image:
                if image.getexif() or (image.format == "PNG" and image.text):
                    yield name, 0, "metadata"
                if {"comment", "xmp", "photoshop", "exif"} & image.info.keys():
                    yield name, 0, "metadata"
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeError:
            continue
        if path.parent == Path(".") and name.startswith("README.") and name.endswith(".md"):
            counts.add(len(re.findall("^## ", text, re.M)))
            if version not in text:
                yield name, 0, "version"
        for number, line in enumerate(text.splitlines(), 1):
            for issue in inspect_text(line, identities):
                yield name, number, issue
            if path.suffix == ".md":
                for pair in LINK.findall(line):
                    target = urlsplit(pair[0] or pair[1])
                    if target.scheme or target.netloc or not target.path:
                        continue
                    dest = (path.parent / unquote(target.path)).resolve()
                    if not dest.is_relative_to(root) or not dest.exists():
                        yield name, number, "relative-link"
    if len(counts) != 1 or "README.ru.md" not in names or ("sorta/exchange.py" in names and "README.ja.md" not in names):
        yield "README.md", 0, "translation-structure"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("version")
    parser.add_argument("licenses", type=Path)
    parser.add_argument("--identity-file", type=Path)
    args = parser.parse_args()
    terms = args.identity_file.read_text(encoding="utf8").splitlines() if args.identity_file else []
    inventory = json.loads(args.licenses.read_text(encoding="utf8"))
    found = False
    for item in review(args.base, args.version, inventory, terms):
        print(json.dumps(item))
        found = True
    raise SystemExit(int(found))
