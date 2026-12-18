"""Download the upstream scenes, objects, and episodes used by NavInOne."""

import argparse
from getpass import getpass
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import requests
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
HM3D = "https://api.matterport.com/resources/habitat"
MULTION = "https://aspis.cmpt.sfu.ca/projects/multion-challenge/2022/challenge/dataset"
CONFIG = "hm3d_annotated_basis.scene_dataset_config.json"


def download(url, path, auth=None):
    print(f"Downloading {url}")
    with requests.get(url, auth=auth, stream=True, timeout=(30, 120)) as response:
        if auth and response.status_code in (401, 403):
            raise SystemExit("Check your HM3D access and Matterport API token ID and secret.")
        response.raise_for_status()
        size = int(response.headers.get("Content-Length", 0)) or None
        with path.open("wb") as out, tqdm(total=size, unit="B", unit_scale=True) as bar:
            for chunk in response.iter_content(1024 * 1024):
                bar.update(out.write(chunk))


def require_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"Missing or empty file: {path}")


def read_config(path):
    require_file(path)
    try:
        config = json.loads(path.read_bytes())
    except ValueError as error:
        raise SystemExit(f"Invalid JSON in {path}: {error}") from error
    if not isinstance(config, dict) or not config:
        raise SystemExit(f"Expected a non-empty JSON object in {path}")
    return config


def check_files(target, pattern, *, companion=None):
    files = set(target.glob(pattern))
    if companion:
        # Detect either half of a pair missing, even when other scenes are complete.
        paired_pattern = str(Path(pattern).with_suffix(companion))
        files.update(path.with_suffix(Path(pattern).suffix) for path in target.glob(paired_pattern))
    if not files:
        raise SystemExit(f"Expected files matching {target / pattern}")
    for path in sorted(files):
        if path.name.endswith(".object_config.json"):
            asset = read_config(path).get("render_asset")
            if not isinstance(asset, str) or not asset.strip():
                raise SystemExit(f"Missing render_asset in {path}")
            require_file(path.parent / asset)
        else:
            require_file(path)
        if companion:
            require_file(path.with_suffix(companion))


def check_hm3d(scenes, config, need_navmesh):
    read_config(config)
    check_files(scenes, "*/*.basis.glb", companion=".navmesh" if need_navmesh else None)
    # Only a subset of HM3D scenes have semantic annotations.
    check_files(scenes, "*/*.semantic.glb", companion=".txt")


def prepare_hm3d(splits, *, need_navmesh=True):
    root = DATA / "scenes/hm3d"
    root.mkdir(parents=True, exist_ok=True)
    config = root / CONFIG
    auth = None
    for split in splits:
        target = root / split
        if target.exists() or target.is_symlink():
            check_hm3d(target, config, need_navmesh)
            continue
        if auth is None:
            auth = (input("Matterport API token ID: ").strip(), getpass("Token secret: "))
        with TemporaryDirectory(dir=root) as tmp:
            scenes = Path(tmp) / split
            archive = Path(tmp) / "hm3d.tar"
            for part in ("habitat", "semantic-annots", "semantic-configs"):
                download(f"{HM3D}/hm3d-{split}-{part}-v0.2.tar", archive, auth)
                with tarfile.open(archive) as tar:
                    tar.extractall(scenes, filter="data")
                archive.unlink()
            # The annotated config resolves paths relative to the parent of both splits.
            have_config = config.exists() or config.is_symlink()
            check_hm3d(scenes, config if have_config else scenes / CONFIG, need_navmesh)
            if not have_config:
                (scenes / CONFIG).rename(config)
            scenes.rename(target)


def install_zip(archive, target, pattern, *, companion=None):
    # Find the directory relative to which the expected pattern matches.
    # Some archives wrap content/ in an extra train/ or val/ directory.
    print(f"Extracting {archive.name} to {target.relative_to(ROOT)}")
    with TemporaryDirectory(dir=target.parent) as tmp:
        with ZipFile(archive) as zf:
            zf.extractall(tmp)
        depth = len(Path(pattern).parts) - 1
        roots = {p.parents[depth] for p in Path(tmp).rglob(pattern) if "__MACOSX" not in p.parts}
        if len(roots) != 1:
            raise SystemExit(f"Expected one directory containing {pattern} in {archive}.")
        source = roots.pop()
        check_files(source, pattern, companion=companion)
        source.rename(target)


def prepare_mp3d():
    target = DATA / "scenes/mp3d"
    pattern = "*/*.navmesh"
    if target.exists() or target.is_symlink():
        check_files(target, pattern, companion=".glb")
        return
    archives = list((ROOT / "outputs/mp3d").rglob("*.zip"))
    if len(archives) != 1:
        raise SystemExit("Expected one MP3D Habitat ZIP under outputs/mp3d/. See README.md.")
    target.parent.mkdir(parents=True, exist_ok=True)
    install_zip(archives[0], target, pattern, companion=".glb")


def multion_package(name, target, pattern):
    if target.exists() or target.is_symlink():
        check_files(target, pattern)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        archive = Path(tmp) / f"{name}.zip"
        download(f"{MULTION}/{name}", archive)
        install_zip(archive, target, pattern)


def prepare_multion(split):
    root = DATA / "multion"
    for name in ("multion_cyl_objects", "multion_real_objects"):
        multion_package(name, root / "objects" / name, "*.object_config.json")
    for package in ("3_ON_CYL", "3_ON_REAL", "5_ON_CYL", "5_ON_REAL"):
        target = root / "data" / package / split
        multion_package(f"{package}_{split}", target, "content/*.json.gz")


def main():
    parser = argparse.ArgumentParser(prog="bash scripts/download_data.sh", description=__doc__)
    parser.add_argument("mode", choices=("train", "eval", "lhpr_vln_114"),
                        help="Training requires the MP3D Habitat ZIP. Use lhpr_vln_114 to skip MultiON.")
    args = parser.parse_args()
    if args.mode == "train":
        prepare_mp3d()
        splits = ["train"]
        manifest = DATA / "navinone_spatial/tasks/train_scenes.json"
        if manifest.exists():
            scenes = json.loads(manifest.read_text())["scenes"]
            # HM3D scene IDs 00800–00899 belong to the upstream validation split.
            if any(s["dataset"].lower() == "hm3d" and s["scene"].startswith("008") for s in scenes):
                splits.append("val")
        prepare_hm3d(splits)
        prepare_multion("train")
    else:
        prepare_hm3d(["val"], need_navmesh=args.mode == "eval")
        if args.mode == "eval":
            prepare_multion("val")
    print(f"Prepared upstream data for {args.mode} in {DATA}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, tarfile.TarError, BadZipFile) as error:
        raise SystemExit(str(error))
