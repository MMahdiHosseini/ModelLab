"""Train your own PyTorch model with automatic epoch logging.

Run from the project root:   python examples/train_example.py
Then open the Experiments / Models pages (the run shows up while it trains if you press "Live").
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from core.autolog import fit
from core.demo import digits_split
from core.tracking import Run

(x, y), (xv, yv), _ = digits_split()
train = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=64, shuffle=True)
val = DataLoader(TensorDataset(torch.from_numpy(xv), torch.from_numpy(yv)), batch_size=256)

model = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(16 * 4 * 4, 10))

# 1) one call: logs every epoch, exports TorchScript, registers + evaluates the model
result = fit(
    model, train, val, epochs=12,
    optimizer=torch.optim.Adam(model.parameters(), 2e-3),
    run_name="my-first-cnn", class_names=[str(i) for i in range(10)],
    register={"name": "my-first-cnn", "task": "image-classification", "input_size": [8, 8], "channels": 1,
              "mean": [0.0], "std": [1.0], "scale_255": True},
)
print("run:", result.run_id, "model:", result.model_id, "best epoch:", result.best_epoch)

# 2) or log manually inside your own loop
with Run("manual-logging-demo", params={"lr": 0.1}) as run:
    for epoch in range(1, 6):
        run.log_epoch(epoch, train_loss=1 / epoch, val_loss=1.2 / epoch, val_acc=1 - 0.5 / epoch)
