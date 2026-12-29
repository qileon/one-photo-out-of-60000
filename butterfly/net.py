import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def setup_determinism():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def make_model(seed, device="cpu"):
    torch.manual_seed(seed)
    model = SmallCNN()
    return model.to(torch.device(device))


def flat_weights(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def perturb_one_weight_ulp(model, flat_idx):
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            if offset + n > flat_idx:
                local = flat_idx - offset
                flat = p.view(-1)
                old_val = float(flat[local].item())
                new_val = float(np.nextafter(np.float32(old_val), np.float32(np.inf)))
                flat[local] = new_val
                return old_val, new_val
            offset += n
    raise IndexError(f"Parameter index {flat_idx} out of range")


def train_model(model, x_train, y_train, batches_dev, lr=0.02, momentum=0.9, checkpoint_steps=None):
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    ckpt_set = set(checkpoint_steps) if checkpoint_steps else set()
    w0 = flat_weights(model).clone()
    snapshots = {}
    steps = batches_dev.shape[0]

    for step_idx in range(steps):
        idx = batches_dev[step_idx]
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_train[idx])
        loss = F.cross_entropy(logits, y_train[idx])
        loss.backward()
        optimizer.step()
        step = step_idx + 1
        if step in ckpt_set:
            snapshots[step] = flat_weights(model).clone()

    w_end = flat_weights(model).clone()
    w0_cpu = w0.cpu()
    snaps_cpu = {s: t.cpu() for s, t in snapshots.items()}
    w_end_cpu = w_end.cpu()
    return w0_cpu, snaps_cpu, w_end_cpu


def evaluate(model, x_test, y_test_np, batch_size=1024):
    model.eval()
    preds_list = []
    probs_list = []
    n = x_test.shape[0]
    with torch.no_grad():
        for start in range(0, n, batch_size):
            logits = model(x_test[start : start + batch_size])
            probs = F.softmax(logits, dim=1)
            top_probs, preds = probs.max(dim=1)
            preds_list.append(preds.cpu().numpy())
            probs_list.append(top_probs.cpu().numpy())
    preds_np = np.concatenate(preds_list).astype(np.int64)
    top_probs_np = np.concatenate(probs_list).astype(np.float32)
    acc = float((preds_np == y_test_np).mean())
    return preds_np, top_probs_np, acc
