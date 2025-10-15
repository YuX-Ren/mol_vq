"""
train_aogpt_qm9.py

Single-GPU training script:
- Uses your QM9 -> FSQ token pipeline to create token sequences (TokenSequenceDataset).
- Wraps the token dataset to provide {'input_ids': tensor} batches compatible with AOGPT.
- Uses AOGPT as model; trains in Random_CL mode (train_mode = 'Random_CL').
- Uses AMP, EMA, cosine LR with warmup, checkpoint saving on val improvement.
- No DDP, no WandB, no generation code.
"""

import os
import time
import math
import random
import torch
import numpy as np
from contextlib import nullcontext
from utlis.ema import ExponentialMovingAverage

# ---------------------------
# User-editable config
# ---------------------------
out_dir = "out"
os.makedirs(out_dir, exist_ok=True)

# Data / FSQ / QM9 (these come from your existing utils)
qm9_root = "data/qm9"
remove_hs = True

# Training
batch_size = 512           # token-sequence batches (adjust to fit GPU)
num_epochs = 1000
gradient_accumulation_steps = 1
learning_rate = 6e-4
weight_decay = 1e-1
beta1, beta2 = 0.9, 0.95
grad_clip = 1.0

# LR schedule
decay_lr = True
warmup_iters = 200
lr_decay_iters = 200000
min_lr = 6e-5

# Model hyperparams (match your FSQ encoder/decoder sizes)
n_layer = 6
n_head = 8
n_embd = 256
dropout = 0.1
bias = True

# Misc
seed = 42
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
compile_model = False

# Random_CL training mode settings
train_mode = 'Random_CL'   # per your request
random_ratio = 0.9         # probability used inside model for randomization if supported

# Evaluation/checkpoint
eval_interval_iters = 2000
save_every_iters = 10000   # fallback periodic save
best_ckpt_name = "best_ckpt.pt"
# ---------------------------

# reproducibility
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

# AMP context
device_type = 'cuda' if 'cuda' in str(device) else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# ---------------------------
# Imports that must exist in your project
# ---------------------------
# - QM9 dataset loader and FSQ utilities from your codebase:
#    QM9, create_token_sequences_from_molecules, TokenSequenceDataset, FSQ encoder/quantizer/decoder
# - AOGPT model and config: AOGPT, AOGPTConfig
#
# Make sure these names/paths match your repo.
# ---------------------------
from utlis.qm9 import QM9
from utlis.utils import create_token_sequences_from_molecules, TokenSequenceDataset  # your utilities
from utlis.rar_model import AOGPT, AOGPTConfig    # AOGPT model variant you used
# Also import FSQ encoder/decoder classes (names as in your code)
from utlis.model import SimpleFSQAutoEncoder, SimpleFSQEncoder, SimpleFSQDecoder, FSQ, FSQGenerator  # if present

# ---------------------------
# Prepare QM9 and FSQ pipeline (same approach as your working code)
# ---------------------------
print("Loading QM9 dataset and FSQ autoencoder artifacts...")

qm9_dataset = QM9(root=qm9_root, removeHs=remove_hs)
perm = torch.randperm(len(qm9_dataset))
qm9_dataset = qm9_dataset[perm]

# small splits (you previously used small subsets; adjust as needed)
qm9_train_dataset = qm9_dataset[:100000]
qm9_val_dataset = qm9_dataset[100000:118000]
qm9_test_dataset = qm9_dataset[118000:]

# Create loaders to feed into FSQ encoder -> token sequences creation
from torch_geometric.loader import DataLoader as GeoDataLoader
fsq_train_loader = GeoDataLoader(qm9_train_dataset, batch_size=1024, shuffle=True, num_workers=8, pin_memory=True)
fsq_val_loader = GeoDataLoader(qm9_val_dataset, batch_size=1024, shuffle=False, num_workers=8, pin_memory=True)



from utlis.model import *
encoder = TransformerEncoder(
    max_num_elements=100,
    d_model=256,
    nhead=8,
    dim_feedforward=256*4,
    activation="gelu",
    dropout=0.0,
    norm_first=True,
    bias=True,
    num_layers=6,
).cuda()

decoder = TransformerDecoder(
    max_num_elements=100,
    d_model=256,
    nhead=8,
    dim_feedforward=256*4,
    activation="gelu",
    dropout=0.0,
    norm_first=True,
    bias=True,
    num_layers=6,
).cuda()
levels = [8, 5, 5, 5]
vocab_size = 1
for lv in levels:
    vocab_size *= lv

quant_conv = torch.nn.Linear(encoder.d_model, len(levels), bias=False).cuda()
post_quant_conv = torch.nn.Linear(len(levels), decoder.d_model, bias=False).cuda()
quantizer = FSQ(levels).cuda()

fsq_auto = SimpleFSQAutoEncoder(encoder, quant_conv, quantizer, post_quant_conv, decoder).cuda()

fsq_enc = SimpleFSQEncoder(encoder, quant_conv).cuda()

fsq_dec = SimpleFSQDecoder(decoder, post_quant_conv).cuda()

# Load the model
fsq_auto.load_state_dict(torch.load("ckpt/fsq_auto_l_8555_E_6_D_6.pth"))
fsq_auto = fsq_auto.cuda()
fsq_auto.eval()


# ---------------------------
# Create token sequences (this uses your existing util)
# ---------------------------
print("Creating token sequences from molecules (train/val)...")
token_sequences = create_token_sequences_from_molecules(fsq_enc, quantizer, fsq_train_loader, max_seq_len=12)
val_token_sequences = create_token_sequences_from_molecules(fsq_enc, quantizer, fsq_val_loader, max_seq_len=12)

print(f"Train sequences: {len(token_sequences)}, Val sequences: {len(val_token_sequences)}, seq shape: {token_sequences.shape}")

# Wrap into your TokenSequenceDataset (must produce (input_seq, target_seq))
train_seq_dataset = TokenSequenceDataset(token_sequences)
val_seq_dataset = TokenSequenceDataset(val_token_sequences)

# ---------------------------
# Adapter wrapper to match AOGPT expected input: {'input_ids': tensor}
# ---------------------------
class RARDatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, token_seq_dataset):
        self.ds = token_seq_dataset

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        # TokenSequenceDataset returns (input_seq, target_seq) or single seq depending on your util
        item = self.ds[idx]
        if isinstance(item, tuple) and len(item) == 2:
            input_seq, target_seq = item
        else:
            # if dataset returns single sequence, use it as input
            input_seq = item
        # ensure integer tensor on CPU (DataLoader will batch and pin_memory)
        return {'input_ids': input_seq}

# DataLoaders for AOGPT training
train_dataset_wrapped = RARDatasetWrapper(train_seq_dataset)
val_dataset_wrapped = RARDatasetWrapper(val_seq_dataset)

train_loader = torch.utils.data.DataLoader(train_dataset_wrapped, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
val_loader = torch.utils.data.DataLoader(val_dataset_wrapped, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

# ---------------------------
# Instantiate AOGPT model
# ---------------------------
print("Initializing AOGPT model...")
model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd,
                  block_size=12, bias=bias, vocab_size=vocab_size, dropout=dropout)
AOGPTconf = AOGPTConfig(**model_args)
model = AOGPT(AOGPTconf).to(device)

# Optional compile (if you want and have PyTorch >=2.0)
if compile_model:
    print("Compiling model (PyTorch 2.x)...")
    model = torch.compile(model)

# ---------------------------
# Optimizer, Scaler, EMA
# ---------------------------
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))
ema = ExponentialMovingAverage(model.parameters(), decay=1 - 1e-4)
print("Optimizer, scaler and EMA initialized.")

# ---------------------------
# LR scheduler function (cosine + warmup)
# ---------------------------
def get_lr(it):
    if it < warmup_iters:
        return learning_rate * it / max(1, warmup_iters)
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)

# ---------------------------
# Evaluation helpers
# ---------------------------
eval_monte_carlo_steps = 10

def estimate_loss_AR(model, data_loader, iters=None):
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for i, batch in enumerate(data_loader):
            X = batch['input_ids'].to(device)
            with ctx:
                _, loss = model(X, mode='AR')
            total += loss.item()
            count += 1
            if iters is not None and i+1 >= iters:
                break
    return total / max(1, count)

def estimate_loss_Random(model, data_loader, iters=None):
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for i, batch in enumerate(data_loader):
            X = batch['input_ids'].to(device)
            # monte carlo averaging
            loss_acc = 0.0
            for _ in range(eval_monte_carlo_steps):
                with ctx:
                    _, l = model(X, mode='Random')
                loss_acc += l.item()
            loss_acc /= eval_monte_carlo_steps
            total += loss_acc
            count += 1
            if iters is not None and i+1 >= iters:
                break
    return total / max(1, count)

# ---------------------------
# Training loop
# ---------------------------
best_val_loss = float('inf')
global_step = 0
tokens_per_iter = batch_size * (train_seq_dataset.seq_len if hasattr(train_seq_dataset, "seq_len") else 1)
print(f"Starting training on {device} dtype={dtype}, tokens/iter approx = {tokens_per_iter}")

for epoch in range(num_epochs):
    model.train()
    epoch_start = time.time()
    running_loss = 0.0
    batch_count = 0

    for batch in train_loader:
        X = batch['input_ids'].to(device)  # shape [B, T]
        # pick mode: use the user-specified mode (Random_CL) for training
        mode = train_mode  # 'Random_CL' - pass straight to model
        lr = get_lr(global_step) if decay_lr else learning_rate
        for g in optimizer.param_groups:
            g['lr'] = lr

        optimizer.zero_grad(set_to_none=True)
        with ctx:
            logits, loss = model(X, mode=mode, random_ratio=random_ratio)
            loss = loss / gradient_accumulation_steps
        scaler.scale(loss).backward()

        # gradient accumulation handling (if >1)
        if (batch_count + 1) % gradient_accumulation_steps == 0:
            if grad_clip != 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model.parameters())
            optimizer.zero_grad(set_to_none=True)

        running_loss += loss.item() * gradient_accumulation_steps
        batch_count += 1
        global_step += 1

        # Logging
        if global_step % 10 == 0:
            avg_loss = running_loss / max(1, batch_count)
            print(f"Epoch {epoch:03d} Step {global_step:06d} lr {lr:.2e} loss {avg_loss:.4f}")

        # Periodic evaluation
        if global_step % eval_interval_iters == 0:
            print("Running evaluation (using EMA weights)...")
            # swap to EMA weights
            ema.store(model.parameters())
            ema.copy_to(model.parameters())

            ar_loss_train = estimate_loss_AR(model, train_loader, iters=50)
            ar_loss_val = estimate_loss_AR(model, val_loader, iters=50)
            rand_loss_train = estimate_loss_Random(model, train_loader, iters=50)
            rand_loss_val = estimate_loss_Random(model, val_loader, iters=50)

            print(f"[Eval] Step {global_step} AR train_loss {ar_loss_train:.4f} val_loss {ar_loss_val:.4f}")
            print(f"[Eval] Step {global_step} Random train_loss {rand_loss_train:.4f} val_loss {rand_loss_val:.4f}")

            # restore weights
            ema.restore(model.parameters())
            model.train()

            # checkpoint best by Random val loss (you can change metric)
            if rand_loss_val < best_val_loss:
                best_val_loss = rand_loss_val
                ckpt = {
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'iter': global_step,
                    'config': {
                        'n_layer': n_layer, 'n_head': n_head, 'n_embd': n_embd,
                        'vocab_size': vocab_size
                    }
                }
                torch.save(ckpt, os.path.join(out_dir, best_ckpt_name))
                print(f"[Checkpoint] New best Random val loss {best_val_loss:.6f} saved to {best_ckpt_name}")

        # Periodic fallback save
        if global_step % save_every_iters == 0:
            ckpt_path = os.path.join(out_dir, f"ckpt_{global_step}.pt")
            torch.save({
                'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'iter': global_step
            }, ckpt_path)
            print(f"[Checkpoint] periodic save to {ckpt_path}")

    epoch_time = time.time() - epoch_start
    epoch_loss = running_loss / max(1, batch_count)
    print(f"Epoch {epoch} finished. time {epoch_time:.1f}s avg_loss {epoch_loss:.4f}")

    # optionally end early if global_step reaches some large threshold
    # (not set here; relies on num_epochs)
print("Training complete.")
