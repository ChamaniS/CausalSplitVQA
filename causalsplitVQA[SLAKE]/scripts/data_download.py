# ============================================================
# get_dataset_statistics_slake_vqarad.py
#
# Computes:
#   - All QA pairs
#   - Yes/No QA
#   - YES
#   - NO
#   - Unique Y/N images
#
# For:
#   - SLAKE: train / validate / test JSON files
#   - VQA-RAD: VQA_RAD Dataset Public.json
# ============================================================
import json
from pathlib import Path
from collections import Counter

SLAKE_ROOT = Path(r"C:\Users\csj5\Projects\Data\Slake\SLAKE")
VQARAD_ROOT = Path(r"C:\Users\csj5\Projects\CausalSplit-VQA[VQA-RAD]"
                   r"\causalsplitVQA[VQA-RAD]"
                   r"\89kps-osfstorage-archive")
VQARAD_JSON = (VQARAD_ROOT / "VQA_RAD Dataset Public.json")

def normalize_answer(answer):
    """
    Convert answer to:
        yes
        no
        None
    """
    if answer is None:
        return None
    answer = str(answer).strip().lower()
    answer = answer.strip(" .,!?:;\"'")
    if answer == "yes":
        return "yes"
    if answer == "no":
        return "no"
    return None
def first_existing_key(row, candidates, ):
    for key in candidates:
        if key in row:
            return key
    return None
def load_json(path, ):
    if not path.exists():
        raise FileNotFoundError(f"File not found:\n{path}")
    with open(path, "r", encoding="utf-8", ) as file:
        data = json.load(file)
    return data
def unwrap_rows(data, ):
    """
    Handle either:
        [ {...}, {...} ]
    or:
        {
            "data": [...]
        }
    etc.
    """
    if isinstance(data, list, ):
        return data
    if isinstance(data, dict, ):
        possible_keys = ["data", "questions", "annotations", "samples", "dataset", ]
        for key in possible_keys:
            if (key in data and isinstance(data[key], list, )):
                return data[key]
    raise RuntimeError("Could not identify the list of QA samples "
                       "inside this JSON file.")

def calculate_statistics(rows, dataset_name, split_name, ):
    if len(rows) == 0:
        return {"All QA pairs": 0, "Yes/No QA": 0, "YES": 0, "NO": 0, "Unique Y/N images": 0, }
    first_row = rows[0]
    print(f"\n{dataset_name} / {split_name}")
    print("Available fields:")
    print(list(first_row.keys()))
    answer_key = first_existing_key(first_row, ["answer", "Answer", "ANSWER", ], )
    image_key = first_existing_key(first_row, ["img_name", "image_name", "image", "image_id", "img_id", "imageid", ], )
    if answer_key is None:
        raise KeyError(f"Could not find answer field in "
        f"{dataset_name}.")
    if image_key is None:
        raise KeyError(f"Could not find image field in "
        f"{dataset_name}.")
    print("Answer field:", answer_key, )
    print("Image field :", image_key, )
    total_qa = len(rows)
    yes_count = 0
    no_count = 0
    unique_binary_images = set()
    for row in rows:
        answer = normalize_answer(row.get(answer_key))
        if answer is None:
            continue
        if answer == "yes":
            yes_count += 1
        elif answer == "no":
            no_count += 1
        image_value = row.get(image_key)
        if image_value is not None:
            unique_binary_images.add(str(image_value))
    return {"All QA pairs": int(total_qa),
        "Yes/No QA": int(yes_count + no_count),
        "YES": int(yes_count),
        "NO": int(no_count),
        "Unique Y/N images": int(len(unique_binary_images)), }
# ============================================================
# SLAKE
# ============================================================
def get_slake_statistics():
    """
    Your SLAKE folder contains:
        train.json
        validate.json
        test.json
    """
    split_files = {"train": SLAKE_ROOT / "train.json",
        "validation": SLAKE_ROOT / "validate.json",
        "test": SLAKE_ROOT / "test.json", }
    results = {}
    for split_name, path in split_files.items():
        print("\n" + "=" * 80)
        print(f"Loading SLAKE {split_name}:")
        print(path)
        data = load_json(path)
        rows = unwrap_rows(data)
        results[split_name] = calculate_statistics(rows, dataset_name="SLAKE", split_name=split_name, )
    return results
# ============================================================
# VQA-RAD SPLIT DETECTION
# ============================================================
def normalize_split_name(value, ):
    if value is None:
        return None
    value = (str(value).strip().lower())
    if value in {"train", "training", }:
        return "train"
    if value in {"val", "valid", "validation", "validate", "dev", }:
        return "validation"
    if value in {"test", "testing", }:
        return "test"
    return None
def detect_vqarad_split_key(rows, ):
    """
    Check common fields that may store the split.
    """
    if not rows:
        return None
    candidates = ["split", "set", "partition", "dataset_split", "data_split", "subset", ]
    for key in candidates:
        if key not in rows[0]:
            continue
        detected = set()
        for row in rows:
            normalized = normalize_split_name(row.get(key))
            if normalized is not None:
                detected.add(normalized)
        if ("train" in detected and "test" in detected):
            return key
    return None
# ============================================================
# VQA-RAD
# ============================================================
def get_vqarad_statistics():
    print("\n" + "=" * 80)
    print("Loading VQA-RAD:")
    print(VQARAD_JSON)
    data = load_json(VQARAD_JSON)
    rows = unwrap_rows(data)
    print("\nVQA-RAD total JSON rows:", len(rows), )
    if len(rows) == 0:
        raise RuntimeError("VQA-RAD JSON is empty.")
    print("\nVQA-RAD fields:")
    print(list(rows[0].keys()))
    split_key = detect_vqarad_split_key(rows)
    if split_key is None:
        print("\n" + "!" * 80)
        print("IMPORTANT: NO TRAIN / VALIDATION / TEST "
              "FIELD WAS FOUND IN THE VQA-RAD JSON.")
        print("!" * 80)
        overall = calculate_statistics(rows, dataset_name="VQA-RAD", split_name="ALL", )
        print("\nOverall VQA-RAD statistics:")
        for key, value in overall.items():
            print(f"  {key:<22}: "
            f"{value:,}")
        print("\nThe public JSON alone therefore cannot "
              "tell us your experimental Train/Validation/Test "
              "sizes.")
        print("\nYou must use the SAME splitting rule or split "
              "files that your VQA-RAD training code used.")
        # Show values of likely fields to help identify
        # whether another field can represent the split.
        print("\nField value examples:")
        for key in rows[0].keys():
            values = []
            for row in rows[:100]:
                value = row.get(key)
                if (isinstance(value, (str, int, float, bool,), ) and value not in values):
                    values.append(value)
                if len(values) >= 8:
                    break
            if values:
                print(f"  {key:<25}: "
                f"{values}")
        return None
    print("\nDetected VQA-RAD split field:", split_key, )
    split_rows = {"train": [],
        "validation": [],
        "test": [], }
    for row in rows:
        split_name = normalize_split_name(row.get(split_key))
        if split_name in split_rows:
            split_rows[split_name].append(row)
    results = {}
    for split_name in ["train", "validation", "test", ]:
        results[split_name] = calculate_statistics(split_rows[split_name], dataset_name="VQA-RAD",
            split_name=split_name, )
    return results

def print_table(dataset_name, stats, ):
    print("\n" + "=" * 80)
    print(dataset_name)
    print("=" * 80)
    header = (f"{'Statistic':<24}"
              f"{'Train':>14}"
              f"{'Validation':>14}"
              f"{'Test':>14}")
    print(header)
    print("-" * 80)
    rows = ["All QA pairs", "Yes/No QA", "YES", "NO", "Unique Y/N images", ]
    for metric in rows:
        print(f"{metric:<24}"
        f"{stats['train'][metric]:>14,}"
        f"{stats['validation'][metric]:>14,}"
        f"{stats['test'][metric]:>14,}")

def print_combined_table(slake, vqarad, ):
    if vqarad is None:
        return
    metrics = ["All QA pairs", "Yes/No QA", "YES", "NO", "Unique Y/N images", ]
    print("\n" + "=" * 120)
    print("FINAL VALUES FOR PAPER TABLE")
    print("=" * 120)
    print(f"{'Statistic':<22}"
    f"{'SLAKE Train':>13}"
    f"{'SLAKE Val':>12}"
    f"{'SLAKE Test':>12}"
    f"{'VQA-RAD Train':>15}"
    f"{'VQA-RAD Val':>14}"
    f"{'VQA-RAD Test':>14}")
    print("-" * 120)
    for metric in metrics:
        print(f"{metric:<22}"
        f"{slake['train'][metric]:>13,}"
        f"{slake['validation'][metric]:>12,}"
        f"{slake['test'][metric]:>12,}"
        f"{vqarad['train'][metric]:>15,}"
        f"{vqarad['validation'][metric]:>14,}"
        f"{vqarad['test'][metric]:>14,}")

def main():
    print("\n" + "=" * 100)
    print("SLAKE + VQA-RAD DATASET STATISTICS")
    print("=" * 100)
    # SLAKE
    slake = get_slake_statistics()
    print_table("SLAKE", slake, )
    # VQA-RAD
    vqarad = get_vqarad_statistics()
    if vqarad is not None:
        print_table("VQA-RAD", vqarad, )
        print_combined_table(slake, vqarad, )
    print("\nDone.")

if __name__ == "__main__":
    main()
