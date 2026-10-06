
from datasets import load_from_disk
from collections import Counter, defaultdict
import hashlib
import numpy as np

PATHVQA_ROOT = r"C:\Users\csj5\Projects\CausalSplit-VQA[PathVQA]\dataset"
SPLITS = ["train", "validation", "test"]

NUM_EXAMPLES_TO_PRINT = 5

def normalize_answer(answer):
    """
    Normalize answer text.
    Returns:
        "yes" if answer is Yes
        "no"  if answer is No
        None  otherwise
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
def normalize_question(question):
    """
    Normalize question for duplicate detection.
    """
    if question is None:
        return ""
    return " ".join(str(question).strip().lower().split())

def get_image_id(image):
    """
    Create a stable identifier for a PIL image.
    PathVQA loaded through Hugging Face may store images directly
    as PIL objects rather than exposing the original image filename.
    We hash the image contents so that identical images used for
    multiple questions receive the same image ID.
    """
    if image is None:
        return "NONE"
    # If the object has a filename and it is available,
    # use it where possible.
    filename = getattr(image, "filename", None)
    if filename:
        return str(filename)
    # Otherwise hash image contents.
    try:
        image_rgb = image.convert("RGB")
        arr = np.asarray(image_rgb)
        hasher = hashlib.md5()
        # Include dimensions to make identifier safer
        hasher.update(str(arr.shape).encode("utf-8"))
        hasher.update(arr.tobytes())
        return hasher.hexdigest()
    except Exception as e:
        raise RuntimeError(f"Could not generate image ID. "
        f"Image type: {type(image)}, error: {e}")

def count_ordered_swaps(n):
    """
    Number of ordered target/donor question swaps for an image
    containing n unique questions.
    For example:
        n = 2 -> 2 swaps
        n = 3 -> 6 swaps
        n = 4 -> 12 swaps
    """
    return n * (n - 1)

def count_unordered_pairs(n):
    """
    Number of unordered question pairs.
    """
    return n * (n - 1) // 2

def analyze_split(dataset, split_name):
    print("\n")
    print("=" * 80)
    print(f"ANALYZING SPLIT: {split_name.upper()}")
    print("=" * 80)
    split = dataset[split_name]
    total_samples = len(split)
    print(f"\nTotal QA pairs: {total_samples:,}")

    yes_no_samples = []
    raw_answer_counter = Counter()
    print("\nScanning dataset...")
    for idx, example in enumerate(split):
        answer_raw = example["answer"]
        raw_answer_counter[str(answer_raw).strip().lower()] += 1
        answer = normalize_answer(answer_raw)
        if answer is None:
            continue
        question = str(example["question"]).strip()
        image_id = get_image_id(example["image"])
        yes_no_samples.append({"index": idx, "image_id": image_id, "question": question,
            "question_normalized": normalize_question(question), "answer": answer, })
    num_yes_no = len(yes_no_samples)
    percentage_yes_no = (100.0 * num_yes_no / total_samples if total_samples > 0 else 0)
    print("\n" + "-" * 80)
    print("YES/NO SUBSET")
    print("-" * 80)
    print(f"Yes/No QA pairs: "
    f"{num_yes_no:,} / {total_samples:,} "
    f"({percentage_yes_no:.2f}%)")

    answer_counter = Counter(sample["answer"] for sample in yes_no_samples)
    yes_count = answer_counter["yes"]
    no_count = answer_counter["no"]
    if num_yes_no > 0:
        yes_pct = 100.0 * yes_count / num_yes_no
        no_pct = 100.0 * no_count / num_yes_no
    else:
        yes_pct = 0
        no_pct = 0
    print("\nClass distribution:")
    print(f"  YES: {yes_count:,} "
    f"({yes_pct:.2f}%)")
    print(f"  NO : {no_count:,} "
    f"({no_pct:.2f}%)")
    if min(yes_count, no_count) > 0:
        imbalance_ratio = (max(yes_count, no_count) / min(yes_count, no_count))
        print(f"  Majority/minority ratio: "
        f"{imbalance_ratio:.3f}")

    image_to_samples = defaultdict(list)
    for sample in yes_no_samples:
        image_to_samples[sample["image_id"]].append(sample)
    unique_images = len(image_to_samples)
    print("\n" + "-" * 80)
    print("IMAGE STATISTICS")
    print("-" * 80)
    print(f"Unique images containing Yes/No questions: "
    f"{unique_images:,}")
    if unique_images > 0:
        questions_per_image = [len(samples) for samples in image_to_samples.values()]
        print(f"Mean Yes/No QA pairs per image: "
        f"{np.mean(questions_per_image):.3f}")
        print(f"Median Yes/No QA pairs per image: "
        f"{np.median(questions_per_image):.1f}")
        print(f"Minimum: "
        f"{np.min(questions_per_image)}")
        print(f"Maximum: "
        f"{np.max(questions_per_image)}")

    question_count_distribution = Counter(len(samples) for samples in image_to_samples.values())
    print("\nNumber of Yes/No QA pairs per image:")
    for num_questions in sorted(question_count_distribution.keys()):
        num_images = question_count_distribution[num_questions]
        percentage = (100.0 * num_images / unique_images if unique_images > 0 else 0)
        print(f"  {num_questions:2d} question(s): "
        f"{num_images:5,d} images "
        f"({percentage:6.2f}%)")

    image_to_unique_samples = {}
    duplicate_question_count = 0
    for image_id, samples in image_to_samples.items():
        unique_question_dict = {}
        for sample in samples:
            q_norm = sample["question_normalized"]
            if q_norm not in unique_question_dict:
                unique_question_dict[q_norm] = sample
            else:
                duplicate_question_count += 1
        image_to_unique_samples[image_id] = list(unique_question_dict.values())
    unique_question_counts = [len(samples) for samples in image_to_unique_samples.values()]
    images_ge_2 = sum(n >= 2 for n in unique_question_counts)
    images_ge_3 = sum(n >= 3 for n in unique_question_counts)
    images_ge_4 = sum(n >= 4 for n in unique_question_counts)
    print("\n" + "-" * 80)
    print("MULTI-QUESTION IMAGE ANALYSIS")
    print("-" * 80)
    print(f"Duplicate Yes/No questions removed for pairing: "
    f"{duplicate_question_count:,}")
    print(f"Images with >= 2 unique Yes/No questions: "
    f"{images_ge_2:,}")
    print(f"Images with >= 3 unique Yes/No questions: "
    f"{images_ge_3:,}")
    print(f"Images with >= 4 unique Yes/No questions: "
    f"{images_ge_4:,}")
    if unique_images > 0:
        print(f"Percentage of Yes/No images eligible for "
        f"question swapping (>=2 questions): "
        f"{100.0 * images_ge_2 / unique_images:.2f}%")

    total_ordered_swaps = 0
    total_unordered_pairs = 0
    same_answer_ordered_swaps = 0
    different_answer_ordered_swaps = 0
    eligible_images = 0
    for image_id, samples in image_to_unique_samples.items():
        n = len(samples)
        if n < 2:
            continue
        eligible_images += 1
        total_ordered_swaps += count_ordered_swaps(n)
        total_unordered_pairs += count_unordered_pairs(n)
        # Count ordered swaps manually so we can
        # separate same-answer vs different-answer.
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                target = samples[i]
                donor = samples[j]
                if target["answer"] == donor["answer"]:
                    same_answer_ordered_swaps += 1
                else:
                    different_answer_ordered_swaps += 1
    print("\n" + "-" * 80)
    print("FUNCTIONAL QUESTION-SWAP FEASIBILITY")
    print("-" * 80)
    print(f"Eligible images: "
    f"{eligible_images:,}")
    print(f"Possible unordered question pairs: "
    f"{total_unordered_pairs:,}")
    print(f"Possible ORDERED target/donor swaps: "
    f"{total_ordered_swaps:,}")
    print(f"  Same-answer ordered swaps: "
    f"{same_answer_ordered_swaps:,}")
    print(f"  Different-answer ordered swaps: "
    f"{different_answer_ordered_swaps:,}")
    if total_ordered_swaps > 0:
        same_pct = (100.0 * same_answer_ordered_swaps / total_ordered_swaps)
        diff_pct = (100.0 * different_answer_ordered_swaps / total_ordered_swaps)
        print(f"\n  Same-answer swaps: "
        f"{same_pct:.2f}%")
        print(f"  Different-answer swaps: "
        f"{diff_pct:.2f}%")

    images_with_both_answers = 0
    for samples in image_to_unique_samples.values():
        answers = {sample["answer"] for sample in samples}
        if "yes" in answers and "no" in answers:
            images_with_both_answers += 1
    print(f"\nImages containing BOTH YES and NO questions: "
    f"{images_with_both_answers:,}")

    print("\n" + "-" * 80)
    print("EXAMPLE MULTI-QUESTION IMAGES")
    print("-" * 80)
    example_count = 0
    # Prefer examples containing both Yes and No
    sorted_images = sorted(image_to_unique_samples.items(), key=lambda item: len(item[1]), reverse=True)
    for image_id, samples in sorted_images:
        if len(samples) < 2:
            continue
        answers = {sample["answer"] for sample in samples}
        # Prefer mixed-answer examples
        if len(answers) < 2:
            continue
        example_count += 1
        print(f"\nExample {example_count}")
        print(f"Image ID: {image_id}")
        print(f"Number of unique Yes/No questions: "
        f"{len(samples)}")
        for q_idx, sample in enumerate(samples, start=1):
            print(f"  Q{q_idx}: "
            f"{sample['question']}")
            print(f"      Answer: "
            f"{sample['answer'].upper()}")
        if example_count >= NUM_EXAMPLES_TO_PRINT:
            break

    if example_count == 0:
        for image_id, samples in sorted_images:
            if len(samples) < 2:
                continue
            example_count += 1
            print(f"\nExample {example_count}")
            print(f"Image ID: {image_id}")
            for q_idx, sample in enumerate(samples, start=1):
                print(f"  Q{q_idx}: "
                f"{sample['question']}")
                print(f"      Answer: "
                f"{sample['answer'].upper()}")
            if example_count >= NUM_EXAMPLES_TO_PRINT:
                break

    print("\n" + "-" * 80)
    print("MOST COMMON RAW ANSWERS")
    print("-" * 80)
    print("This helps verify that the Yes/No filtering "
          "did not miss variants.\n")
    for answer, count in raw_answer_counter.most_common(20):
        print(f"  {answer!r:<40} {count:>7,d}")

    return {"split": split_name, "total": total_samples, "yes_no": num_yes_no, "yes": yes_count, "no": no_count,
        "unique_images": unique_images, "eligible_images": eligible_images, "ordered_swaps": total_ordered_swaps,
        "same_answer_swaps": same_answer_ordered_swaps, "different_answer_swaps": different_answer_ordered_swaps,
        "images_with_both_answers": images_with_both_answers, }

def main():
    print("=" * 80)
    print("PATHVQA DATASET ANALYSIS FOR CAUSALSPLIT-VQA")
    print("=" * 80)
    print("\nLoading dataset from:")
    print(PATHVQA_ROOT)
    dataset = load_from_disk(PATHVQA_ROOT)
    print("\nDataset loaded successfully:")
    print(dataset)
    available_splits = list(dataset.keys())
    print("\nAvailable splits:", available_splits)
    results = []
    for split_name in SPLITS:
        if split_name not in dataset:
            print(f"\nWARNING: Split '{split_name}' "
            f"not found. Skipping.")
            continue
        result = analyze_split(dataset, split_name)
        results.append(result)

    print("\n\n")
    print("=" * 100)
    print("FINAL PATHVQA YES/NO SUMMARY")
    print("=" * 100)
    header = (f"{'Split':<12}"
              f"{'Total':>10}"
              f"{'Yes/No':>10}"
              f"{'YES':>10}"
              f"{'NO':>10}"
              f"{'Images':>10}"
              f"{'Eligible':>12}"
              f"{'Swaps':>12}")
    print(header)
    print("-" * 100)
    for r in results:
        print(f"{r['split']:<12}"
        f"{r['total']:>10,d}"
        f"{r['yes_no']:>10,d}"
        f"{r['yes']:>10,d}"
        f"{r['no']:>10,d}"
        f"{r['unique_images']:>10,d}"
        f"{r['eligible_images']:>12,d}"
        f"{r['ordered_swaps']:>12,d}")

    if results:
        combined_total = sum(r["total"] for r in results)
        combined_yes_no = sum(r["yes_no"] for r in results)
        combined_yes = sum(r["yes"] for r in results)
        combined_no = sum(r["no"] for r in results)
        combined_eligible = sum(r["eligible_images"] for r in results)
        combined_swaps = sum(r["ordered_swaps"] for r in results)
        combined_same_swaps = sum(r["same_answer_swaps"] for r in results)
        combined_diff_swaps = sum(r["different_answer_swaps"] for r in results)
        print("-" * 100)
        print(f"{'TOTAL':<12}"
        f"{combined_total:>10,d}"
        f"{combined_yes_no:>10,d}"
        f"{combined_yes:>10,d}"
        f"{combined_no:>10,d}"
        f"{'--':>10}"
        f"{combined_eligible:>12,d}"
        f"{combined_swaps:>12,d}")
        print("\nOverall Yes/No percentage:")
        print(f"  {combined_yes_no:,} / "
        f"{combined_total:,} = "
        f"{100.0 * combined_yes_no / combined_total:.2f}%")
        print("\nOverall Yes/No class balance:")
        print(f"  YES: {combined_yes:,} "
        f"({100.0 * combined_yes / combined_yes_no:.2f}%)")
        print(f"  NO : {combined_no:,} "
        f"({100.0 * combined_no / combined_yes_no:.2f}%)")
        print("\nFunctional question-swap availability:")
        print(f"  Eligible images: "
        f"{combined_eligible:,}")
        print(f"  Ordered swaps: "
        f"{combined_swaps:,}")
        print(f"  Same-answer swaps: "
        f"{combined_same_swaps:,}")
        print(f"  Different-answer swaps: "
        f"{combined_diff_swaps:,}")
    print("\n" + "=" * 100)
    print("ANALYSIS COMPLETE")
    print("=" * 100)
    print("\nFor CausalSplit-VQA, the most important numbers "
          "are the TEST split:")
    print("  1. Number of Yes/No QA pairs")
    print("  2. YES/NO class balance")
    print("  3. Unique images")
    print("  4. Images with >=2 unique Yes/No questions")
    print("  5. Ordered question swaps")
    print("  6. Same-answer vs different-answer swaps")

if __name__ == "__main__":
    main()
