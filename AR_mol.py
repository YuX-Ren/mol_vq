from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import torch
from torch.utils.data import ConcatDataset
from torch_geometric.data import Data
# from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader
from utlis.qm9 import QM9
# set seed
torch.manual_seed(42)
# QM9 dataset
from functools import partial

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# shuffle with seed
qm9_dataset = QM9(
    root="data/qm9",
    removeHs=True,
)
perm = torch.randperm(len(qm9_dataset))
dataset = qm9_dataset[perm]

qm9_train_dataset = dataset[:100]
qm9_val_dataset = dataset[100:118]
qm9_test_dataset = dataset[118:136]
# all to gpu
qm9_train_loader = DataLoader(qm9_train_dataset, batch_size=1024, shuffle=True, pin_memory=True, num_workers=8)
qm9_val_loader = DataLoader(qm9_val_dataset, batch_size=1024, shuffle=False, pin_memory=True, num_workers=8)
qm9_test_loader = DataLoader(qm9_test_dataset, batch_size=1024, shuffle=False, pin_memory=True, num_workers=8)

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

levels = [8, 5, 5, 5] # target size 2^8, actual size 240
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

from utlis.utils import create_token_sequences_from_molecules, TokenSequenceDataset

# Generate token sequences from training data
print("Creating token sequences for autoregressive training...")
token_sequences = create_token_sequences_from_molecules(fsq_enc, quantizer, qm9_train_loader, max_seq_len=12)
val_token_sequences = create_token_sequences_from_molecules(fsq_enc, quantizer, qm9_val_loader, max_seq_len=12)

print(f"Created {len(token_sequences)} training sequences")
print(f"Created {len(val_token_sequences)} validation sequences")
print(f"Sequence shape: {token_sequences.shape}")

# Calculate vocab size
vocab_size = 1
for level in levels:
    vocab_size *= level
print(f"FSQ vocab size: {vocab_size}")

# Check a sample sequence
sample_seq = token_sequences[0]
print(f"Sample sequence: {sample_seq[:10]}")  # First 10 tokens

# Create autoregressive model
ar_model = AutoregressiveTransformer(
    vocab_size=vocab_size,
    d_model=256,
    nhead=8,
    num_layers=6,
    dim_feedforward=256*4,
    dropout=0.1,
    max_seq_len=30,
).cuda()

print(f"Autoregressive model parameters: {sum(p.numel() for p in ar_model.parameters() if p.requires_grad):,}")



train_dataset = TokenSequenceDataset(token_sequences)
val_dataset = TokenSequenceDataset(val_token_sequences)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=1024, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1024, shuffle=False)

print(f"Training batches: {len(train_loader)}")
print(f"Validation batches: {len(val_loader)}")
import os, torch, tqdm
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

# Training loop for autoregressive model half precision
def train_autoregressive_model(model, train_loader, val_loader, num_epochs=50, lr=1e-4):
    model = model
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    best_val_loss = float('inf')
    epoch_pbar = tqdm.tqdm(range(num_epochs), desc="Training Autoregressive Model")
    for epoch in epoch_pbar:
        # Training
        model.train().cuda()
        train_loss = 0
        train_batches = 0
        
        for input_seq, target_seq in train_loader:
            input_seq, target_seq = input_seq.cuda(), target_seq.cuda()
            
            optimizer.zero_grad()
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16): 
                logits, loss = model(input_seq, target_seq)
            # logits, loss = model(input_seq, target_seq)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            train_batches += 1
        
        # Validation
        model.eval()
        val_loss = 0
        val_batches = 0
        
        with torch.no_grad():
            for input_seq, target_seq in val_loader:
                input_seq, target_seq = input_seq.cuda(), target_seq.cuda()
                with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits, loss = model(input_seq, target_seq)
                # logits, loss = model(input_seq, target_seq)
                val_loss += loss.item()
                val_batches += 1
        
        train_loss /= train_batches
        val_loss /= val_batches
        
        scheduler.step()
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # torch.save(model.state_dict(), 'best_ar_model.pt')
        
        if epoch % 10 == 0:
            epoch_pbar.set_description(f"Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")

# Train the autoregressive model
print("Training autoregressive model...")
train_autoregressive_model(ar_model, train_loader, val_loader, num_epochs=1000)
# save the model
torch.save(ar_model.state_dict(), 'ckpt/ar_model_l_6_fsq_auto_l_8555_E_6_D_6_test.pt')

ar_model.load_state_dict(torch.load('ckpt/ar_model_l_6_fsq_auto_l_8555_E_6_D_6_test.pt'))
ar_model.eval()

# Create the complete generator
generator = FSQGenerator(
    generative_model=ar_model,
    fsq_quantizer=quantizer,
    fsq_decoder=fsq_dec,
    levels=levels,
    generative_model_type='ar'
).cuda()

print("Generator created successfully!")

# Generate some molecules
print("\nGenerating molecules...")
generated_molecules = generator.generate_molecules(
    batch_size=5,
    max_length=25,
    temperature=0.8,
    top_k=50
)

print(f"Generated {len(generated_molecules)} molecules")

# Analyze generated molecules
for i, mol in enumerate(generated_molecules):
    print(f"\nMolecule {i+1}:")
    print(f"  Number of atoms: {mol['num_atoms']}")
    print(f"  Token sequence length: {len(mol['token_sequence'])}")
    print(f"  Predicted atom types: {torch.argmax(mol['atom_types'], dim=-1).cpu().numpy()}")
    print(f"  Position shape: {mol['pos'].shape}")
    # save the molecule as a xyz file
    atom_types = torch.argmax(mol['atom_types'], dim=-1).cpu().numpy()
    num_to_atoms = {1: 'H', 6: 'C', 7: 'N', 8: 'O', 9: 'F'}
    with open(f"generated_molecule_{i+1}.xyz", "w") as f:
        f.write(f"{mol['num_atoms']}\n")
        f.write(f"Generated molecule {i+1}\n")
        for i in range(mol['num_atoms']):
            f.write(f"{num_to_atoms[atom_types[i]]} {mol['pos'][i, 0].item():.3f} {mol['pos'][i, 1].item():.3f} {mol['pos'][i, 2].item():.3f}\n")

# Compare with real molecules from dataset
print("\n" + "="*50)
print("Comparison with real molecules:")
print("="*50)