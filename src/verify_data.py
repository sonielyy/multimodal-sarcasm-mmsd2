import json
from pathlib import Path
from PIL import Image

DATA_DIR = Path("data/text_json_final")
IMAGE_DIR = Path("data/dataset_image")
SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", "")


def load_image_ids(split_name: str) -> set[str]:
    json_path = DATA_DIR / f"{split_name}.json"
    with open(json_path, "r", encoding="utf-8") as file:
        records = json.load(file)
    return {str(item["image_id"]) for item in records}


def resolve_image_path(image_id: str) -> Path | None:
    for extension in IMAGE_EXTENSIONS:
        candidate = IMAGE_DIR / f"{image_id}{extension}"
        if candidate.is_file():
            return candidate
    return None


def check_split_overlaps(split_ids: dict[str, set[str]]) -> None:
    print("=== Split Overlap Check ===")
    pairs = (("train", "valid"), ("train", "test"), ("valid", "test"))
    for first, second in pairs:
        overlap = split_ids[first] & split_ids[second]
        print(f"{first} vs {second}: {len(overlap)} overlapping IDs")


def check_image_integrity(all_ids: set[str]) -> list[tuple[str, str]]:
    corrupted = []
    for image_id in sorted(all_ids):
        path = resolve_image_path(image_id)
        if path is None:
            corrupted.append((image_id, "missing file"))
            continue
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as error:
            corrupted.append((image_id, str(error)))
    return corrupted


def main() -> None:
    split_ids = {name: load_image_ids(name) for name in SPLITS}
    check_split_overlaps(split_ids)

    all_ids = set().union(*split_ids.values())
    print(f"\n=== Image Integrity Check ({len(all_ids)} unique IDs) ===")
    corrupted = check_image_integrity(all_ids)
    print(f"Corrupted or unreadable images: {len(corrupted)}")
    for image_id, reason in corrupted[:10]:
        print(f"  - {image_id}: {reason}")


if __name__ == "__main__":
    main()