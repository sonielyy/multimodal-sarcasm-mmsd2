import json
import random
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

DATA_DIR = Path("data/text_json_final")
IMG_DIR = Path("data/dataset_image")
OUT_DIR = Path("results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_split(split_name: str) -> pd.DataFrame:
    path = DATA_DIR / f"{split_name}.json"
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # Print raw schema once so you know exact keys for Phase 1
    if split_name == "train":
        sample_item = raw[0] if isinstance(raw, list) else next(iter(raw.values()))
        print(f"[Schema check] type={type(raw).__name__}, keys={list(sample_item.keys())}")
        print(f"[Sample entry] {sample_item}\n")

    records = raw if isinstance(raw, list) else list(raw.values())
    df = pd.DataFrame(records)
    df["split"] = split_name
    return df


def find_image_path(image_id) -> Path | None:
    stem = str(image_id)
    for ext in (".jpg", ".jpeg", ".png", ""):
        candidate = IMG_DIR / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def main():
    splits = {s: load_split(s) for s in ("train", "valid", "test")}
    all_df = pd.concat(splits.values(), ignore_index=True)

    # Identify exact column names flexibly
    text_col = "text" if "text" in all_df.columns else all_df.columns[1]
    img_col = "image_id" if "image_id" in all_df.columns else "id"
    label_col = "label"

    print("=== Split Sizes & Class Balance ===")
    for name, df in splits.items():
        counts = df[label_col].value_counts().sort_index().to_dict()
        pos_pct = (df[label_col] == 1).mean() * 100
        print(f"{name:5s} | total={len(df):6d} | labels={counts} | sarcastic={pos_pct:.2f}%")

    print("\n=== Text Length (Word Count) ===")
    word_lens = all_df[text_col].astype(str).str.split().str.len()
    print(word_lens.describe(percentiles=[0.5, 0.9, 0.95, 0.99]).round(2))

    # Check image availability on disk
    all_df["img_path"] = all_df[img_col].apply(find_image_path)
    missing = all_df["img_path"].isna().sum()
    print(f"\n=== Image Check ===")
    print(f"Found: {len(all_df) - missing} / {len(all_df)} | Missing: {missing}")

    # Plot 4 sarcastic + 4 non-sarcastic random training examples
    train_valid = all_df[(all_df["split"] == "train") & (all_df["img_path"].notna())]
    sarc = train_valid[train_valid[label_col] == 1].sample(4, random_state=42)
    nonsarc = train_valid[train_valid[label_col] == 0].sample(4, random_state=42)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for row, (group, title_prefix) in enumerate([(sarc, "Sarcastic (1)"), (nonsarc, "Non-Sarcastic (0)")]):
        for col, (_, item) in enumerate(group.iterrows()):
            ax = axes[row, col]
            img = Image.open(item["img_path"]).convert("RGB")
            ax.imshow(img)
            caption = str(item[text_col])
            if len(caption) > 75:
                caption = caption[:72] + "..."
            ax.set_title(f"{title_prefix}\n{caption}", fontsize=9, wrap=True)
            ax.axis("off")

    plt.tight_layout()
    out_path = OUT_DIR / "eda_samples.png"
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved visual sample grid to: {out_path}")


if __name__ == "__main__":
    main()