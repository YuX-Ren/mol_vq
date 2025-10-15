import numpy as np
import torch
from torch_geometric.loader import DataLoader
from utlis.qm9 import QM9
from utlis.model import *
# set seed

import tqdm

def init_dataset():
    qm9_dataset = QM9(
        root="data/qm9",
    )
    perm = torch.randperm(len(qm9_dataset))
    dataset = qm9_dataset[perm]
    multiplier = 1000
    qm9_train_dataset = qm9_dataset[:100*multiplier]
    qm9_val_dataset = qm9_dataset[100*multiplier:118*multiplier]
    # qm9_test_dataset = qm9_dataset[110*multiplier:]
    qm9_train_loader = DataLoader(qm9_train_dataset, batch_size=256, shuffle=True, pin_memory=True)
    qm9_val_loader = DataLoader(qm9_val_dataset, batch_size=256, shuffle=False, pin_memory=True)
    # qm9_test_loader = DataLoader(qm9_test_dataset, batch_size=256, shuffle=False, pin_memory=True)

    return qm9_train_loader, qm9_val_loader, None
    
# Training loop for diffusion model
def train_diffusion_model(model, train_loader, val_loader, num_epochs=50, lr=1e-4):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    best_val_loss = float('inf')
    epoch_pbar = tqdm.tqdm(range(num_epochs), desc="Training Diffusion Model")
    
    for epoch in epoch_pbar:
        # Training
        model.train().cuda()
        train_loss = 0
        train_batches = 0
        
        for target_seq in train_loader:
            target_seq = target_seq.cuda()
            batch_size = target_seq.shape[0]
            
            optimizer.zero_grad()
            
            # Sample random timesteps for each sequence in the batch
            timesteps = torch.rand(batch_size, device=target_seq.device)
            # timesteps = torch.tensor([0.1] * batch_size, device=target_seq.device)
            
            # Forward pass (model will add noise internally)
            logits, loss = model(input_ids=target_seq, timesteps=timesteps, target_ids=target_seq)
            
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
            for target_seq in val_loader:
                target_seq = target_seq.cuda()
                batch_size = target_seq.shape[0]
                
                # Sample random timesteps for validation
                timesteps = torch.rand(batch_size, device=target_seq.device)
                logits, loss = model(input_ids=target_seq, timesteps=timesteps, target_ids=target_seq)
                val_loss += loss.item()
                val_batches += 1
        
        train_loss /= train_batches
        val_loss /= val_batches
        # write the train and val loss to a file
        with open('train_loss.txt', 'a') as f:
            f.write(f"{train_loss:.4f}\n")
        with open('val_loss.txt', 'a') as f:
            f.write(f"{val_loss:.4f}\n")
        scheduler.step()
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_diffusion_model_l_8555_E_8_D_6.pt')
        
        epoch_pbar.set_description(f"Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")
        # epoch_pbar.set_description(f"Train Loss = {train_loss:.4f}")
# Example usage for training diffusion model
def setup_and_train_diffusion_model(fsq_sequences,levels):
    """Setup and train the diffusion model."""
    from utlis.utils import DiffusionDataset

    
    # Create diffusion dataset
    diffusion_dataset = DiffusionDataset(fsq_sequences)
    
    # Split dataset
    train_size = int(0.8 * len(diffusion_dataset))
    val_size = len(diffusion_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(diffusion_dataset, [train_size, val_size])
    
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=1024, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1024, shuffle=False)
    
    # Create diffusion model
    vocab_size = 1
    for level in levels:
        vocab_size *= level
    diffusion_model = DiffusionLLM(
        vocab_size=vocab_size,
        d_model=384,
        nhead=8,
        num_layers=12,
        dim_feedforward=384*4,
        dropout=0.1,
        max_seq_len=20,
        num_timesteps=5
    )
    
    print("Training diffusion model...")
    train_diffusion_model(diffusion_model, train_loader, val_loader, num_epochs=10000)
    
    # Save the model
    torch.save(diffusion_model.state_dict(), 'diffusion_model_l_8555_E_8_D_6.pt',)
    diffusion_model.load_state_dict(torch.load('best_diffusion_model_l_8555_E_8_D_6_pre.pt'))
    return diffusion_model

# Comparison function to test both models
def test_generation_quality(generator):
    """Compare generation quality between autoregressive and diffusion models."""

    
    print("\nGenerating samples with Diffusion Model:")

    generated_molecules = generator.generate_molecules(batch_size=5, max_length=10, temperature=1.0, top_k=5)
    for i, mol in enumerate(generated_molecules):
        print(f"\nMolecule {i+1}:")
        print(f"  Number of atoms: {mol['num_atoms']}")
        print(f"  Token sequence length: {len(mol['token_sequence'])}")
        print(f"  Predicted atom types: {torch.argmax(mol['atom_types'], dim=-1).cpu().numpy()}")
        print(f"  Position shape: {mol['pos'].shape}")
        # save the molecule as a xyz file
        atom_types = torch.argmax(mol['atom_types'], dim=-1).cpu().numpy()
        num_to_atoms = {1: 'H', 6: 'C', 7: 'N', 8: 'O', 9: 'F'}
        with open(f"diff_generated_molecule_{i+1}.xyz", "w") as f:
            f.write(f"{mol['num_atoms']}\n")
            f.write(f"Generated molecule {i+1}\n")
            for i in range(mol['num_atoms']):
                f.write(f"{num_to_atoms[atom_types[i]]} {mol['pos'][i, 0].item():.3f} {mol['pos'][i, 1].item():.3f} {mol['pos'][i, 2].item():.3f}\n")

    
    return generated_molecules

if __name__ == "__main__":
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    qm9_train_loader, qm9_val_loader, qm9_test_loader = init_dataset()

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
    fsq_auto.load_state_dict(torch.load("fsq_auto_l_8555_E_6_D_6.pth"))
    fsq_auto = fsq_auto.cuda()
    fsq_auto.eval()


    from utlis.utils import create_token_sequences_from_molecules, TokenSequenceDataset

    # Generate token sequences from training data
    print("Creating token sequences for autoregressive training...")
    token_sequences = create_token_sequences_from_molecules(fsq_enc, quantizer, qm9_train_loader, max_seq_len=12, levels=levels)
    val_token_sequences = create_token_sequences_from_molecules(fsq_enc, quantizer, qm9_val_loader, max_seq_len=12, levels=levels)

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
    print(f"Sample sequence: {sample_seq}")  # First 10 tokens
    diffusion_model = setup_and_train_diffusion_model(token_sequences,levels)
    from utlis.model import FSQGenerator
    generator = FSQGenerator(
        generative_model=diffusion_model,
        fsq_quantizer=quantizer,
        fsq_decoder=fsq_dec,
        levels=levels,
        generative_model_type='diffusion'
    ).cuda()

    test_generation_quality(generator)