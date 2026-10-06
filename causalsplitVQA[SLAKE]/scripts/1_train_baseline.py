import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from causalsplit.data import SlakeDataset
from causalsplit.models import FrozenVisionEncoder, FrozenQuestionEncoder, ServerVQAModel

SLAKE_ROOT = r"C:\Users\csj5\Projects\Data\Slake\SLAKE"
BATCH_SIZE = 8
NUM_EPOCHS = 100
LEARNING_RATE = 2e-4
MODEL_SAVE_PATH = PROJECT_ROOT / "baseline_best.pth"

def collate(batch):
    images = torch.stack([sample["image"] for sample in batch])
    questions = [sample["question"] for sample in batch]
    labels = torch.stack([sample["label"] for sample in batch])
    return {"image": images, "question": questions, "label": labels}

class BaselineVQA(nn.Module):
    def __init__(self):
        super().__init__()
        # ----------------------------------------
        # Frozen image encoder
        # ----------------------------------------
        self.vision_encoder = FrozenVisionEncoder(name="vit_small_patch16_224", pretrained=True)
        # ----------------------------------------
        # Frozen question encoder
        # ----------------------------------------
        self.question_encoder = FrozenQuestionEncoder(name="distilbert-base-uncased")
        # ----------------------------------------
        # Trainable server VQA model
        # ----------------------------------------
        self.vqa_model = ServerVQAModel(visual_dim=self.vision_encoder.dim, question_dim=self.question_encoder.dim,
            hidden_dim=384, num_classes=2)

    def forward(self, images, questions):
        device = images.device
        with torch.no_grad():
            visual_tokens = self.vision_encoder(images)
            question_embedding = (self.question_encoder(questions, device))
        logits = self.vqa_model(visual_tokens, question_embedding)
        return logits

# ============================================================
# TRAIN ONE EPOCH
# ============================================================
def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for batch in dataloader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        questions = batch["question"]
        logits = model(images, questions)
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        batch_size = labels.size(0)
        total_loss += (loss.item() * batch_size)
        predictions = torch.argmax(logits, dim=1)
        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size
    epoch_loss = (total_loss / total_samples)
    epoch_accuracy = (total_correct / total_samples)
    return epoch_loss, epoch_accuracy

# ============================================================
# EVALUATION
# ============================================================
@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for batch in dataloader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        questions = batch["question"]
        logits = model(images, questions)
        loss = criterion(logits, labels)
        batch_size = labels.size(0)
        total_loss += (loss.item() * batch_size)
        predictions = torch.argmax(logits, dim=1)
        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size
    loss = (total_loss / total_samples)
    accuracy = (total_correct / total_samples)
    return loss, accuracy

# ============================================================
# MAIN
# ============================================================
def main():
    print("\n==========================================")
    print("causalsplit - SLAKE Baseline VQA")
    print("==========================================\n")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print("\nLoading SLAKE datasets...")
    train_dataset = SlakeDataset(slake_root=SLAKE_ROOT, split="train", english_only=True, closed_only=True)
    val_dataset = SlakeDataset(slake_root=SLAKE_ROOT, split="validate", english_only=True, closed_only=True)
    test_dataset = SlakeDataset(slake_root=SLAKE_ROOT, split="test", english_only=True, closed_only=True)
    print("Train samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Test samples:", len(test_dataset))

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, collate_fn=collate)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=collate)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=collate)
    print("\nBuilding baseline VQA model...")
    model = BaselineVQA()
    model = model.to(device)
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in trainable_parameters)
    print(f"Total parameters: "f"{total_params:,}")
    print(f"Trainable parameters: "f"{trainable_params:,}")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(trainable_parameters, lr=LEARNING_RATE, weight_decay=1e-4)
    best_val_accuracy = 0.0
    print("\nStarting baseline training...\n")
    for epoch in range(NUM_EPOCHS):
        train_loss, train_acc = (train_one_epoch(model, train_loader, optimizer, criterion, device))
        val_loss, val_acc = (evaluate(model, val_loader, criterion, device))
        print(f"Epoch "f"{epoch + 1}/{NUM_EPOCHS}")
        print(f"Train loss : "f"{train_loss:.4f}")
        print(f"Train acc  : "f"{train_acc:.4f}")
        print(f"Val loss   : "f"{val_loss:.4f}")
        print(f"Val acc    : "f"{val_acc:.4f}")
        print("----------------------------------")
        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print("Best model saved!")
    print("\nLoading best model...")
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    test_loss, test_accuracy = evaluate(model, test_loader, criterion, device)
    print("\n==========================================")
    print("FINAL BASELINE RESULTS")
    print("==========================================")
    print(f"Best Validation Accuracy: "f"{best_val_accuracy:.4f}")
    print(f"Test Loss: "f"{test_loss:.4f}")
    print(f"Test Accuracy: "f"{test_accuracy:.4f}")
    print("\nSaved model:")
    print(MODEL_SAVE_PATH)
    print("==========================================\n")

if __name__ == "__main__":
    main()
