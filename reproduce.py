"""Prepare a pinned ReChorus tree and launch the two-dataset experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
TMP = HERE.parent / "tmp"
FRAMEWORK = TMP / "ReChorus-master"
PIN = "c164ec4303cc20ddcfbd1b57de366a481811d1e5"
URL = f"https://codeload.github.com/THUwangcy/ReChorus/zip/{PIN}"
DATASETS = ["Grocery_and_Gourmet_Food", "MovieLens_1M"]


def run(*args):
    print(">", *args, flush=True)
    subprocess.run([sys.executable, *args], cwd=HERE, check=True)


def check(filename, digest):
    if hashlib.sha256(filename.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected contents: {filename}. Keep a clean copy of the pinned files.")


def prepare_framework():
    hashes = json.loads((HERE / "rechorus_files.json").read_text(encoding="utf8"))
    missing = []
    for name, digest in hashes.items():
        path = FRAMEWORK / name
        if path.is_file():
            check(path, digest)
        else:
            missing.append(name)
    if not missing:
        return
    archive = TMP / "framework.zip"
    if not archive.is_file():
        TMP.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=120) as resp:
            archive.write_bytes(resp.read())
    with ZipFile(archive) as z:
        prefix = z.namelist()[0].split("/")[0] + "/"
        for name in missing:
            data = z.read(prefix + name)
            if hashlib.sha256(data).hexdigest() != hashes[name]:
                raise ValueError(f"Expected ReChorus {PIN}, got a mismatch in {name}")
            file = FRAMEWORK / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--movie-archive", type=Path, help="GroupLens ml-1m.zip")
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--output", type=Path, default=HERE / "rerun")
    args = p.parse_args()
    prepare_framework()
    run("test_sansa.py", "-v")
    if not all((FRAMEWORK / "data/MovieLens_1M" / f"{part}.csv").exists()
               for part in ("train", "dev", "test")):
        extra = ["--archive", str(args.movie_archive.resolve())] if args.movie_archive else []
        run("prepare_movie.py", *extra)
    for name in DATASETS:
        ref = json.loads((HERE / "results" / (name + "_audit.json")).read_text(encoding="utf8"))
        for part in ("train", "dev", "test"):
            check(FRAMEWORK / "data" / name / (part + ".csv"), ref[part + "_sha256"])
    if args.prepare_only:
        return
    out = str(args.output.resolve())
    device = ["--device", args.device] if args.device else []
    run("baselines.py", "--output", out, *device)
    for name in DATASETS:
        run("experiment.py", "--dataset", name, "--output", out)
        run("experiment.py", "--dataset", name, "--factor", "post", "--output", out)
    run("analyze.py", "--results", out, "--audit")


if __name__ == "__main__":
    main()

