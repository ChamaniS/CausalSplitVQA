import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from datasets import load_from_disk
from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel

PATHVQA_ROOT = (r"C:\Users\csj5\Projects\CausalSplit-VQA[PathVQA]\dataset")
BATCH_SIZE = 8
NUM_EPOCHS = 40
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 8
SEED = 42
MODEL_SAVE_PATH = (PROJECT_ROOT / "baseline_best_pathvqa.pth")

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ImageNet normalization used by standard ViT models.
IMAGE_TRANSFORM = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                      transforms.Normalize(mean=[0.485, 0.456, 0.406, ],
                                                           std=[0.229, 0.224, 0.225, ], ), ])

class PathVQADataset(Dataset):
    """
    PathVQA binary Yes/No dataset.
    Uses the official Hugging Face PathVQA splits but keeps only
    samples whose answer is exactly Yes or No.
    Label mapping:
        NO  -> 0
        YES -> 1
    """
    def __init__(self, pathvqa_root, split, transform=None, ):
        super().__init__()
        self.pathvqa_root = pathvqa_root
        self.split = split
        self.transform = transform
        print(f"\nLoading PathVQA split: {split}")
        dataset_dict = load_from_disk(pathvqa_root)
        if split not in dataset_dict:
            raise ValueError(f"Split '{split}' not found. "
                             f"Available splits: "
                             f"{list(dataset_dict.keys())}")
        full_dataset = dataset_dict[split]
        print(f"Original {split} QA pairs: "
              f"{len(full_dataset):,}")
        self.indices = []
        self.labels = []
        yes_count = 0
        no_count = 0
        for idx in range(len(full_dataset)):
            answer = full_dataset[idx]["answer"]
            answer = self.normalize_answer(answer)
            if answer == "yes":
                self.indices.append(idx)
                self.labels.append(1)
                yes_count += 1
            elif answer == "no":
                self.indices.append(idx)
                self.labels.append(0)
                no_count += 1
        self.dataset = full_dataset
        print(f"Yes/No {split} QA pairs: "
              f"{len(self.indices):,}")
        print(f"  YES: {yes_count:,}")
        print(f"  NO : {no_count:,}")
        if len(self.indices) == 0:
            raise RuntimeError(f"No Yes/No samples found "
                               f"in split '{split}'.")

    @staticmethod
    def normalize_answer(answer):
        if answer is None:
            return None
        answer = str(answer)
        answer = answer.strip().lower()
        answer = answer.strip(" .,!?:;\"'")
        if answer == "yes":
            return "yes"
        if answer == "no":
            return "no"
        return None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        original_index = self.indices[index]
        sample = self.dataset[original_index]
        image = sample["image"]
        image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        question = str(sample["question"]).strip()
        label = torch.tensor(self.labels[index], dtype=torch.long, )
        return {"image": image, "question": question, "label": label, "original_index": original_index, }


def collate(batch):
    images = torch.stack([sample["image"] for sample in batch])
    questions = [sample["question"] for sample in batch]
    labels = torch.stack([sample["label"] for sample in batch])
    original_indices = [sample["original_index"] for sample in batch]
    return {"image": images, "question": questions, "label": labels, "original_index": original_indices, }


class BaselineVQA(nn.Module):
    def __init__(self):
        super().__init__()
        # Frozen image encoder
        self.vision_encoder = (FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True, ))
        # Frozen question encoder
        self.question_encoder = (FrozenQuestionEncoder(name="distilbert-base-uncased"))
        # Explicitly freeze encoders
        for parameter in (self.vision_encoder.parameters()):
            parameter.requires_grad = False
        for parameter in (self.question_encoder.parameters()):
            parameter.requires_grad = False
        # Trainable server VQA model
        self.vqa_model = ServerVQAModel(visual_dim=self.vision_encoder.dim, question_dim=self.question_encoder.dim,
                                        hidden_dim=384, num_classes=2, )

    def forward(self, images, questions, ):
        device = images.device
        with torch.no_grad():
            visual_tokens = (self.vision_encoder(images))
            question_embedding = (self.question_encoder(questions, device, ))
        logits = self.vqa_model(visual_tokens, question_embedding, )
        return logits

def train_one_epoch(model, dataloader, optimizer, criterion, device, ):
    model.train()
    # Keep frozen encoders in evaluation mode.
    model.vision_encoder.eval()
    model.question_encoder.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for batch_idx, batch in enumerate(dataloader):
        images = batch["image"].to(device, non_blocking=True, )
        labels = batch["label"].to(device, non_blocking=True, )
        questions = batch["question"]
        logits = model(images, questions, )
        loss = criterion(logits, labels, )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        batch_size = labels.size(0)
        total_loss += (loss.item() * batch_size)
        predictions = torch.argmax(logits, dim=1, )
        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size
    epoch_loss = (total_loss / total_samples)
    epoch_accuracy = (total_correct / total_samples)
    return (epoch_loss, epoch_accuracy,)

@torch.no_grad()
def evaluate(model, dataloader, criterion, device, ):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    yes_correct = 0
    yes_total = 0
    no_correct = 0
    no_total = 0
    for batch in dataloader:
        images = batch["image"].to(device, non_blocking=True, )
        labels = batch["label"].to(device, non_blocking=True, )
        questions = batch["question"]
        logits = model(images, questions, )
        loss = criterion(logits, labels, )
        batch_size = labels.size(0)
        total_loss += (loss.item() * batch_size)
        predictions = torch.argmax(logits, dim=1, )
        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size
        yes_mask = (labels == 1)
        no_mask = (labels == 0)
        yes_total += (yes_mask.sum().item())
        no_total += (no_mask.sum().item())
        yes_correct += ((predictions[yes_mask] == labels[yes_mask]).sum().item())
        no_correct += ((predictions[no_mask] == labels[no_mask]).sum().item())
    average_loss = (total_loss / total_samples)
    accuracy = (total_correct / total_samples)
    yes_accuracy = (yes_correct / yes_total if yes_total > 0 else 0.0)
    no_accuracy = (no_correct / no_total if no_total > 0 else 0.0)
    balanced_accuracy = (yes_accuracy + no_accuracy) / 2.0
    return {"loss": average_loss, "accuracy": accuracy, "yes_accuracy": yes_accuracy, "no_accuracy": no_accuracy,
            "balanced_accuracy": balanced_accuracy, }

def main():
    print("\n"
          "==========================================")
    print("CausalSplit-VQA - PathVQA Baseline VQA")
    print("==========================================\n")
    set_seed(SEED)
    print(f"Random seed: {SEED}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, )
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), )
        print("CUDA version:", torch.version.cuda, )
    print("\nLoading PathVQA datasets...")
    train_dataset = PathVQADataset(pathvqa_root=PATHVQA_ROOT, split="train", transform=IMAGE_TRANSFORM, )
    val_dataset = PathVQADataset(pathvqa_root=PATHVQA_ROOT, split="validation", transform=IMAGE_TRANSFORM, )
    test_dataset = PathVQADataset(pathvqa_root=PATHVQA_ROOT, split="test", transform=IMAGE_TRANSFORM, )
    print("\n==========================================")
    print("FINAL YES/NO DATASET SIZES")
    print("==========================================")
    print("Train samples:", len(train_dataset), )
    print("Validation samples:", len(val_dataset), )
    print("Test samples:", len(test_dataset), )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
                              pin_memory=torch.cuda.is_available(), collate_fn=collate, )
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
                            pin_memory=torch.cuda.is_available(), collate_fn=collate, )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
                             pin_memory=torch.cuda.is_available(), collate_fn=collate, )
    print("\nBuilding baseline VQA model...")
    model = BaselineVQA()
    model = model.to(device)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(parameter.numel() for parameter in trainable_parameters)
    print(f"Total parameters: "f"{total_params:,}")
    print(f"Trainable parameters: "f"{trainable_params:,}")
    print(f"Frozen parameters: "f"{total_params - trainable_params:,}")
    criterion = (nn.CrossEntropyLoss())
    optimizer = torch.optim.AdamW(trainable_parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, )
    best_val_accuracy = 0.0
    best_epoch = 0
    epochs_without_improvement = 0
    print("\nStarting PathVQA baseline training...\n")
    for epoch in range(NUM_EPOCHS):
        train_loss, train_acc = (train_one_epoch(model, train_loader, optimizer, criterion, device, ))
        val_metrics = evaluate(model, val_loader, criterion, device, )
        val_loss = (val_metrics["loss"])
        val_acc = (val_metrics["accuracy"])
        print(f"Epoch "f"{epoch + 1}/{NUM_EPOCHS}")
        print(f"Train loss : "f"{train_loss:.4f}")
        print(f"Train acc  : "f"{train_acc:.4f}")
        print(f"Val loss   : "f"{val_loss:.4f}")
        print(f"Val acc    : "f"{val_acc:.4f}")
        print(f"Val YES acc: "f"{val_metrics['yes_accuracy']:.4f}")
        print(f"Val NO acc : "f"{val_metrics['no_accuracy']:.4f}")
        print(f"Val bal acc: "f"{val_metrics['balanced_accuracy']:.4f}")
        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            torch.save({"epoch": best_epoch, "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(), "best_val_accuracy": best_val_accuracy,
                        "seed": SEED, "dataset": "PathVQA", "task": "binary_yes_no",
                        "label_mapping": {"no": 0, "yes": 1, },
                        "model_config": {"vision_encoder": "vit_small_patch16_224",
                                         "question_encoder": "distilbert-base-uncased", "hidden_dim": 384,
                                         "num_classes": 2, }, }, MODEL_SAVE_PATH, )
            print("Best model saved!")
        else:
            epochs_without_improvement += 1
        print(f"Best val acc: "f"{best_val_accuracy:.4f} " f"(epoch {best_epoch})")
        print(f"Early stopping counter: "f"{epochs_without_improvement}/"f"{EARLY_STOPPING_PATIENCE}")
        print("----------------------------------")
        if (epochs_without_improvement >= EARLY_STOPPING_PATIENCE):
            print("\nEarly stopping triggered.")
            break
    print("\nLoading best model...")
    checkpoint = torch.load(MODEL_SAVE_PATH, map_location=device, )
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded checkpoint from "
          f"epoch {checkpoint['epoch']}")
    val_metrics = evaluate(model, val_loader, criterion, device, )
    test_metrics = evaluate(model, test_loader, criterion, device, )
    print("\n"
          "==========================================")
    print("FINAL PATHVQA BASELINE RESULTS")
    print("==========================================")
    print(f"Best Epoch: "f"{checkpoint['epoch']}")

    print("\nValidation:")
    print(f"  Loss              : "f"{val_metrics['loss']:.4f}")
    print(f"  Accuracy          : "f"{val_metrics['accuracy']:.4f}")
    print(f"  YES Accuracy      : "f"{val_metrics['yes_accuracy']:.4f}")
    print(f"  NO Accuracy       : "f"{val_metrics['no_accuracy']:.4f}")
    print(f"  Balanced Accuracy : "f"{val_metrics['balanced_accuracy']:.4f}")

    print("\nTest:")
    print(f"  Loss              : "f"{test_metrics['loss']:.4f}")
    print(f"  Accuracy          : "f"{test_metrics['accuracy']:.4f}")
    print(f"  YES Accuracy      : "f"{test_metrics['yes_accuracy']:.4f}")
    print(f"  NO Accuracy       : "f"{test_metrics['no_accuracy']:.4f}")
    print(f"  Balanced Accuracy : "f"{test_metrics['balanced_accuracy']:.4f}")
    print("\nDataset sizes:")
    print(f"  Train      : "f"{len(train_dataset):,}")
    print(f"  Validation : "f"{len(val_dataset):,}")
    print(f"  Test       : "f"{len(test_dataset):,}")
    print("\nSaved model:")
    print(MODEL_SAVE_PATH)
    print("==========================================\n")

if __name__ == "__main__":
    main()
