import json
import re
import shutil
import zipfile
from pathlib import Path

DOWNLOADS_DIR = Path.home() / "Downloads"
ZIP_PATTERNS = ("Jobs_*.zip", "Home_*.zip", "Days_and_Time_*.zip")
TMP_EXTRACT_DIR = Path("data/raw/_tmp_extract")
NEW_SIGNS_DIR = Path("data/raw/new_signs")
LABEL_MAP_PATH = Path("data/processed/label_map.json")
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


def clean_sign_name(folder_name: str) -> str:
    # Converts "12. Bedroom" -> "bedroom" to match label_map.json format
    no_prefix = re.sub(r"^\d+\.\s*", "", folder_name).strip().lower()
    return re.sub(r"[^a-z0-9]", "", no_prefix)


def main():
    with open(LABEL_MAP_PATH, "r") as f:
        existing_labels = set(json.load(f).keys())

    zip_files = []
    for pattern in ZIP_PATTERNS:
        zip_files.extend(sorted(DOWNLOADS_DIR.glob(pattern)))

    if not zip_files:
        raise FileNotFoundError(f"No matching INCLUDE zip files found in {DOWNLOADS_DIR}")

    NEW_SIGNS_DIR.mkdir(parents=True, exist_ok=True)
    if TMP_EXTRACT_DIR.exists():
        shutil.rmtree(TMP_EXTRACT_DIR)
    TMP_EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

    copied_signs = set()
    total_videos = 0

    for zpath in zip_files:
        print(f"Extracting {zpath.name}...")
        target_dir = TMP_EXTRACT_DIR / zpath.stem
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(target_dir)

        for folder in sorted(target_dir.rglob("*")):
            if not folder.is_dir():
                continue
            videos = [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
            if not videos:
                continue

            sign_name = clean_sign_name(folder.name)
            if not sign_name or sign_name in existing_labels:
                continue

            dest_sign_dir = NEW_SIGNS_DIR / sign_name
            dest_sign_dir.mkdir(parents=True, exist_ok=True)

            for vid in videos:
                dest_file = dest_sign_dir / f"{zpath.stem}_{vid.name}"
                if not dest_file.exists():
                    shutil.copy2(vid, dest_file)
                    total_videos += 1

            copied_signs.add(sign_name)

    shutil.rmtree(TMP_EXTRACT_DIR, ignore_errors=True)
    print(f"\nUnpacked {len(copied_signs)} new sign folders ({total_videos} videos) into {NEW_SIGNS_DIR}:")
    print(", ".join(sorted(copied_signs)))


if __name__ == "__main__":
    main()