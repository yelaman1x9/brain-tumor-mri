"""Download the Figshare brain tumor dataset (Jun Cheng et al.) and unpack it.

Source: https://figshare.com/articles/dataset/brain_tumor_dataset/1512427 (version 8)

Every archive is checked against the MD5 published by Figshare, so a broken
download is detected instead of silently producing a smaller dataset.
Uses only the Python standard library.

Usage: python scripts/download_data.py
"""
import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_URL = "https://ndownloader.figshare.com/files/"
EXPECTED_MAT_FILES = 3064

# (Figshare file id, file name, MD5)
ARCHIVES = [
    (3381290, "brainTumorDataPublic_1-766.zip", "74b949ad33f042e6e103523091cd1428"),
    (3381296, "brainTumorDataPublic_767-1532.zip", "7e8a875500d2c8a346f270538e29890e"),
    (3381293, "brainTumorDataPublic_1533-2298.zip", "8227bf6080cb71f15a88be8d25c79ae7"),
    (3381302, "brainTumorDataPublic_2299-3064.zip", "b378a80d6174e5317d59eb28430c6652"),
]


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(file_id: int, name: str, md5: str, zip_dir: Path) -> Path:
    """Download one archive unless a correct copy already exists."""
    target = zip_dir / name
    if target.exists() and md5sum(target) == md5:
        print(f"[skip] {name} already downloaded, MD5 ok", flush=True)
        return target

    print(f"[get ] {name}", flush=True)
    partial = target.with_name(target.name + ".part")
    with urllib.request.urlopen(f"{BASE_URL}{file_id}", timeout=60) as response, open(partial, "wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)

    actual = md5sum(partial)
    if actual != md5:
        raise RuntimeError(f"MD5 mismatch for {name}: expected {md5}, got {actual}")
    partial.replace(target)
    print(f"[ ok ] {name}, MD5 ok", flush=True)
    return target


def extract_mat_files(archive: Path, mat_dir: Path) -> int:
    """Extract only the .mat files, flattened into one folder."""
    count = 0
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            name = Path(member.filename).name
            if member.is_dir() or not name.endswith(".mat"):
                continue
            with zf.open(member) as src, open(mat_dir / name, "wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    zip_dir, mat_dir = args.raw_dir / "zips", args.raw_dir / "mat"
    zip_dir.mkdir(parents=True, exist_ok=True)
    mat_dir.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=len(ARCHIVES)) as pool:
        archives = list(pool.map(lambda a: download(*a, zip_dir), ARCHIVES))

    for archive in archives:
        print(f"[unzip] {archive.name}: {extract_mat_files(archive, mat_dir)} .mat files", flush=True)

    total = len(list(mat_dir.glob("*.mat")))
    print(f"Total .mat files in {mat_dir}: {total}")
    if total != EXPECTED_MAT_FILES:
        sys.exit(f"ERROR: expected {EXPECTED_MAT_FILES} files, found {total}")


if __name__ == "__main__":
    main()
