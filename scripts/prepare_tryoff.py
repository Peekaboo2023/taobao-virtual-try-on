from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/ixarchakos/try-off-anyone.git"
REV = "e3c78b529f659106d37b66237bc5acd9832206a9"


def prepare(root, source=URL):
    target = root / "try-off-anyone"
    if target.exists():
        raise SystemExit(f"Directory already exists, leaving unchanged: {target}")
    with TemporaryDirectory(dir=root) as temp:
        work = Path(temp) / "source"
        run(["git", "-c", "core.autocrlf=false", "clone", "--no-checkout", source, str(work)], check=True)
        run(["git", "checkout", "--detach", REV], cwd=work, check=True)
        run(["git", "apply", str(root / "scripts/tryoff.patch")], cwd=work, check=True)
        work.rename(target)


if __name__ == "__main__":
    prepare(ROOT)
