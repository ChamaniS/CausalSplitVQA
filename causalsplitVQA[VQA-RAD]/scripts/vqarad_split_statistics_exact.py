# ============================================================
# vqarad_split_statistics_exact.py
#
# Recreate the VQA-RAD image-disjoint split:
#   Train      70%
#   Validation 15%
#   Test       15%
#   Seed       42
#
# Then print:
#   - All QA pairs
#   - Yes/No QA
#   - YES
#   - NO
#   - Unique Y/N images
#
# IMPORTANT:
#   The split is performed by UNIQUE IMAGE, not QA pair.
# ============================================================
import json
import random
from pathlib import Path

VQARAD_JSON = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[VQA-RAD]"
                   r"\causalsplitVQA[VQA-RAD]"
                   r"\89kps-osfstorage-archive"
                   r"\VQA_RAD Dataset Public.json")
SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def normalize_answer(answer):
    if answer is None:
        return None
    answer = (str(answer).strip().lower().strip(" .,!?:;\"'"))
    if answer == "yes":
        return "yes"
    if answer == "no":
        return "no"
    return None


def load_vqarad():
    if not VQARAD_JSON.exists():
        raise FileNotFoundError(f"VQA-RAD JSON not found:\n{VQARAD_JSON}")
    with open(VQARAD_JSON, "r", encoding="utf-8", ) as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise RuntimeError("Expected VQA-RAD JSON to contain a list.")
    return data


def group_by_image(rows):
    by_image = defaultdict(list)
    for row in rows:
        image_name = str(row["image_name"])
        by_image[image_name].append(row)
    return by_image


def create_image_split(by_image):
    image_names = sorted(by_image.keys())
    rng = random.Random(SEED)
    rng.shuffle(image_names)
    n_images = len(image_names)
    n_train = int(TRAIN_RATIO * n_images)
    n_val = int(VAL_RATIO * n_images)
    # Remaining images go to test.
    n_test = (n_images - n_train - n_val)
    train_images = set(image_names[:n_train])
    val_images = set(image_names[n_train:
                                 n_train + n_val])
    test_images = set(image_names[n_train + n_val:])
    print("\nIMAGE SPLIT")
    print(f"Total unique images : {n_images}")
    print(f"Train images        : {len(train_images)}")
    print(f"Validation images   : {len(val_images)}")
    print(f"Test images         : {len(test_images)}")
    print("\nImage overlap checks:")
    print("Train / Val:", len(train_images & val_images), )
    print("Train / Test:", len(train_images & test_images), )
    print("Val / Test:", len(val_images & test_images), )
    return {"train": train_images, "validation": val_images, "test": test_images, }


def calculate_statistics(by_image, split_images, ):
    all_qa_pairs = 0
    yes_count = 0
    no_count = 0
    unique_yn_images = set()
    for image_name in split_images:
        rows = by_image[image_name]
        # ALL questions for this image:
        # open + closed
        all_qa_pairs += len(rows)
        image_has_binary_question = False
        for row in rows:
            answer = normalize_answer(row.get("answer"))
            if answer == "yes":
                yes_count += 1
                image_has_binary_question = True
            elif answer == "no":
                no_count += 1
                image_has_binary_question = True
        if image_has_binary_question:
            unique_yn_images.add(image_name)
    return {"All QA pairs": int(all_qa_pairs), "Yes/No QA": int(yes_count + no_count), "YES": int(yes_count),
            "NO": int(no_count), "Unique Y/N images": int(len(unique_yn_images)), }


def print_table(stats, ):
    metrics = ["All QA pairs", "Yes/No QA", "YES", "NO", "Unique Y/N images", ]
    print("\n" + "=" * 78)
    print("VQA-RAD DATASET STATISTICS")
    print("=" * 78)
    print(f"{'Statistic':<24}"
          f"{'Train':>14}"
          f"{'Validation':>14}"
          f"{'Test':>14}")
    print("-" * 78)
    for metric in metrics:
        print(f"{metric:<24}"
              f"{stats['train'][metric]:>14,}"
              f"{stats['validation'][metric]:>14,}"
              f"{stats['test'][metric]:>14,}")


def main():
    print("\n" + "=" * 90)
    print("VQA-RAD EXACT IMAGE-LEVEL SPLIT STATISTICS")
    print("=" * 90)
    rows = load_vqarad()
    print(f"\nTotal QA pairs in public JSON: "
          f"{len(rows):,}")
    by_image = group_by_image(rows)
    print(f"Total unique images: "
          f"{len(by_image):,}")
    split_images = create_image_split(by_image)
    stats = {}
    for split_name in ["train", "validation", "test", ]:
        stats[split_name] = calculate_statistics(by_image, split_images[split_name], )
    print_table(stats)
    print("\nSanity checks:")
    total_all_qa = sum(stats[split]["All QA pairs"] for split in stats)
    total_binary_qa = sum(stats[split]["Yes/No QA"] for split in stats)
    total_yes = sum(stats[split]["YES"] for split in stats)
    total_no = sum(stats[split]["NO"] for split in stats)
    print(f"All QA total       : "
          f"{total_all_qa:,} "
          f"(expected 2,248)")
    print(f"Yes/No QA total    : "
          f"{total_binary_qa:,} "
          f"(expected 1,193)")
    print(f"YES total          : "
          f"{total_yes:,} "
          f"(expected 587)")
    print(f"NO total           : "
          f"{total_no:,} "
          f"(expected 606)")


if __name__ == "__main__":
    main()
