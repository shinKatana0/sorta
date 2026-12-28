"""Compare or explicitly copy only the verified B1 bundle into a repository."""
import argparse
import json
import shutil
from pathlib import Path

from generate import sha

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-root", required=True, type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    repo = args.target_root.resolve()
    if not (repo / ".git").exists():
        raise SystemExit("Target must be an existing repository/worktree root")
    target = (repo / "docs/integration/v1").resolve()
    target.relative_to(repo)
    if target == ROOT:
        raise SystemExit("Source and destination must differ")
    sums = json.loads((ROOT / "SHA256SUMS.json").read_bytes())
    names = [*sums["files"], "SHA256SUMS.json"]
    for name, digest in sums["files"].items():
        if sha((ROOT / name).read_bytes()) != digest:
            raise SystemExit("Unsealed source: " + name)
    actual = {p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()
              and not any(part in p.parts for part in ("bin", "obj", "__pycache__"))}
    if actual - set(names):
        raise SystemExit("Unexpected target files; no files removed: " + ", ".join(sorted(actual - set(names))))
    different = []
    for name in names:
        dest = target / name
        dest.resolve().relative_to(target)
        if not dest.exists() or dest.read_bytes() != (ROOT / name).read_bytes():
            different.append(name)
            if args.write:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, dest)
    print(f"{'COPIED' if args.write else 'DIFFERENT'}: {len(different)} files")
    if different and not args.write:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
