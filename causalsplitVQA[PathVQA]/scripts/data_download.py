from datasets import load_dataset

dataset = load_dataset(
    "flaviagiammarino/path-vqa"
)

save_path = r"C:\Users\csj5\Projects\CausalSplit-VQA[PathVQA]"

dataset.save_to_disk(save_path)

print("Saved PathVQA to:")
print(save_path)

print(dataset)