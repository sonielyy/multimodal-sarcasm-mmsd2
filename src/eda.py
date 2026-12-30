import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

DATA_DIR = Path("data/text_json_final")
IMAGE_DIR = Path("data/dataset_image")
OUTPUT_DIR = Path("results")
SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", "")
SAMPLES_PER_CLASS = 3
MAX_CAPTION_LENGTH = 75
SEED = 15


def load_split(split_name: str) -> pd.DataFrame:
    json_path = DATA_DIR / f"{split_name}.json"
    with open(json_path, "r", encoding="utf-8") as file:
        raw_data = json.load(file)

    records = raw_data if isinstance(raw_data, list) else list(raw_data.values())
    dataframe = pd.DataFrame(records)
    dataframe["split"] = split_name
    return dataframe


def print_schema_preview(dataframe: pd.DataFrame) -> None:
    sample_record = dataframe.drop(columns=["split"]).iloc[0].to_dict()
    print(f"[Schema check] keys={list(sample_record.keys())}")
    print(f"[Sample entry] {sample_record}\n")


def find_image_path(image_id: int | str) -> Path | None:
    stem = str(image_id)
    for extension in IMAGE_EXTENSIONS:
        candidate = IMAGE_DIR / f"{stem}{extension}"
        if candidate.is_file():
            return candidate
    return None


def print_split_summary(splits: dict[str, pd.DataFrame], label_column: str) -> None:
    print("=== Split Sizes & Class Balance ===")
    for split_name, dataframe in splits.items():
        label_counts = dataframe[label_column].value_counts().sort_index().to_dict()
        sarcastic_pct = (dataframe[label_column] == 1).mean() * 100
        print(
            f"{split_name:5s} | total={len(dataframe):6d} | "
            f"labels={label_counts} | sarcastic={sarcastic_pct:.2f}%"
        )


def print_text_length_summary(dataframe: pd.DataFrame, text_column: str) -> None:
    print("\n=== Text Length (Word Count) ===")
    word_counts = dataframe[text_column].astype(str).str.split().str.len()
    print(word_counts.describe(percentiles=[0.5, 0.9, 0.95, 0.99]).round(2))


def print_image_availability(dataframe: pd.DataFrame) -> None:
    total_count = len(dataframe)
    missing_count = dataframe["image_path"].isna().sum()
    found_count = total_count - missing_count
    print("\n=== Image Check ===")
    print(f"Found: {found_count} / {total_count} | Missing: {missing_count}")


def truncate_caption(text: str, max_length: int = MAX_CAPTION_LENGTH) -> str:
    if len(text) <= max_length:
        return text
    return f"{text[:max_length - 3]}..."


def save_sample_grid(
    dataframe: pd.DataFrame,
    text_column: str,
    label_column: str,
    output_path: Path,
    seed: int = SEED,
) -> None:
    eligible = dataframe[(dataframe["split"] == "train") & (dataframe["image_path"].notna())]
    sarcastic_samples = eligible[eligible[label_column] == 1].sample(
        SAMPLES_PER_CLASS, random_state=seed
    )
    non_sarcastic_samples = eligible[eligible[label_column] == 0].sample(
        SAMPLES_PER_CLASS, random_state=seed
    )

    sample_groups = (
        ("Sarcastic (1)", sarcastic_samples),
        ("Non-Sarcastic (0)", non_sarcastic_samples),
    )

    figure, axes = plt.subplots(2, SAMPLES_PER_CLASS, figsize=(16, 8))
    for row_index, (title_prefix, group) in enumerate(sample_groups):
        for col_index, (_, row) in enumerate(group.iterrows()):
            axis = axes[row_index, col_index]
            with Image.open(row["image_path"]) as image:
                axis.imshow(image.convert("RGB"))
            caption = truncate_caption(str(row[text_column]))
            axis.set_title(f"{title_prefix}\n{caption}", fontsize=9, wrap=True)
            axis.axis("off")

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    print(f"\nSaved visual sample grid to: {output_path}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    splits = {split_name: load_split(split_name) for split_name in SPLITS}
    full_dataset = pd.concat(splits.values(), ignore_index=True)

    text_column = "text"
    image_id_column = "image_id"
    label_column = "label"

    print_schema_preview(splits["train"])
    print_split_summary(splits, label_column)
    print_text_length_summary(full_dataset, text_column)

    full_dataset["image_path"] = full_dataset[image_id_column].apply(find_image_path)
    print_image_availability(full_dataset)

    output_path = OUTPUT_DIR / "eda_samples.png"
    save_sample_grid(full_dataset, text_column, label_column, output_path, seed=SEED)


if __name__ == "__main__":
    main()