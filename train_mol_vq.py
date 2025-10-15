from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import torch
from torch.utils.data import ConcatDataset
from torch_geometric.data import Data
# from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader
from utlis.qm9 import QM9
from utlis.model import *
from torch_geometric.utils import to_dense_batch

# set seed
def init_dataset():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # shuffle with seed
    qm9_dataset = QM9(
        root="data/qm9",
    )
    perm = torch.randperm(len(qm9_dataset))
    dataset = qm9_dataset[perm]
    rate = 10000
    qm9_train_dataset = dataset[:100000//rate]
    qm9_val_dataset = dataset[100000//rate:118000//rate]
    qm9_test_dataset = dataset[118000//rate:136000//rate]
    # qm9_train_dataset = [d.to(device) for d in qm9_train_dataset]
    # qm9_val_dataset = [d.to(device) for d in qm9_val_dataset]
    # qm9_test_dataset = [d.to(device) for d in qm9_test_dataset]
    # all to gpu
    qm9_train_loader = DataLoader(qm9_train_dataset, batch_size=512, shuffle=True, pin_memory=True, num_workers=16)
    qm9_val_loader = DataLoader(qm9_val_dataset, batch_size=256, shuffle=False, pin_memory=True, num_workers=16)
    # qm9_test_loader = DataLoader(qm9_test_dataset, batch_size=256, shuffle=False, pin_memory=True, num_workers=1)
    return qm9_train_loader, qm9_val_loader, None

def init_model():
    encoder = TransformerEncoder(
        max_num_elements=100,
        d_model=256,
        nhead=8,
        dim_feedforward=256*4,
        activation="gelu",
        dropout=0.0,
        norm_first=True,
        bias=True,
        num_layers=3,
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

    # levels = [8, 5, 5, 5] # target size 2^8, actual size 240
    # quant_conv = torch.nn.Linear(encoder.d_model, len(levels), bias=False).cuda()
    # post_quant_conv = torch.nn.Linear(len(levels), decoder.d_model, bias=False).cuda()
    # quantizer = FSQ(levels).cuda()
    quant_conv = torch.nn.Linear(encoder.d_model, 32, bias=False).cuda()
    post_quant_conv = torch.nn.Linear(32, decoder.d_model, bias=False).cuda()
    quantizer = None
    fsq_auto = SimpleFSQAutoEncoder(encoder, quant_conv, quantizer, post_quant_conv, decoder).cuda()

    fsq_enc = SimpleFSQEncoder(encoder, quant_conv).cuda()

    fsq_dec = SimpleFSQDecoder(decoder, post_quant_conv).cuda()

    return fsq_auto, fsq_enc, fsq_dec

import tqdm
mse_loss = torch.nn.MSELoss().cuda()
entropy_loss = torch.nn.CrossEntropyLoss().cuda()

def criterion(x_recon, batch):
    pos_loss = mse_loss(x_recon["pos"], batch["pos"])
    atom_loss = entropy_loss(x_recon["atom_types"], batch["atom_types"])
    # add distance loss multiply a coefficient determined by the distance between the atoms
    # if distance is less than 2.0, multiply the loss by 10, otherwise multiply the loss by 1
    target_distance = torch.norm(batch["pos"].unsqueeze(1) - batch["pos"].unsqueeze(0), dim=2)
    pred_distance = torch.norm(x_recon["pos"].unsqueeze(1) - x_recon["pos"].unsqueeze(0), dim=2)
    distance_loss = torch.abs(target_distance - pred_distance)
    mask = (target_distance < 2.0).float()
    distance_loss = (distance_loss * mask * 10 + (1 - mask) * distance_loss).mean()
    loss = pos_loss + atom_loss + distance_loss 
    return loss, pos_loss, atom_loss, distance_loss


def train_step(model, batch, optimizer, criterion):
    model.train()
    optimizer.zero_grad()
    x_recon, indices = model(batch)
    loss, pos_loss, atom_loss, distance_loss = criterion(x_recon, batch)
    loss.backward()
    optimizer.step()
    return loss.item(), pos_loss.item(), atom_loss.item(), distance_loss.item(), indices

def val_step(model, batch, criterion):
    model.eval()
    with torch.no_grad():
        x_recon, indices = model(batch)
        loss, pos_loss, atom_loss, distance_loss = criterion(x_recon, batch)
        # calculate the rmsd for each molecule
        batch_pos, token_mask = to_dense_batch(batch["pos"], batch.batch)
        x_recon_pos, _ = to_dense_batch(x_recon["pos"], batch.batch)
        sq_diff = ((batch_pos - x_recon_pos)**2).sum(dim=2)   # [B, N]
        sq_diff = sq_diff * token_mask                       # mask 掉 padding
        mse = sq_diff.sum(dim=1) / token_mask.sum(dim=1)     # [B]
        rmsd = mse**0.5                                      # [B]
    return loss.item(), pos_loss.item(), atom_loss.item(), distance_loss.item(), indices, rmsd.mean()
# print progress bar
def train(model, train_loader, val_loader, optimizer, criterion, num_epochs):
    epoch_pbar = tqdm.tqdm(range(num_epochs), desc=f'Training')
    for epoch in epoch_pbar:
        # train_pbar = tqdm.tqdm(train_loader, desc=f'Training Epoch {epoch+1}/{num_epochs}')
        train_loss = 0
        val_loss = 0
        act_ratio = 0
        batch_size = train_loader.batch_size
        train_pos_loss = 0
        train_atom_loss = 0
        train_distance_loss = 0
        for batch in train_loader:
            loss, pos_loss, atom_loss, distance_loss, indices = train_step(model, batch.cuda(), optimizer, criterion)
            train_loss += loss
            train_pos_loss += pos_loss
            train_atom_loss += atom_loss
            train_distance_loss += distance_loss
            # active_indices = indices.unique().numel()

            # act_ratio += active_indices / 1000
            # train_pbar.set_postfix({'loss': f'{loss:.4f}'})
            
        # val_pbar = tqdm.tqdm(val_loader, desc=f'Validation Epoch {epoch+1}/{num_epochs}')
        if epoch % 10 == 0:
            val_loss = 0
            val_pos_loss = 0
            val_atom_loss = 0
            val_distance_loss = 0
            val_rmsd = 0
            for batch in val_loader:
                loss, pos_loss, atom_loss, distance_loss, indices, rmsd = val_step(model, batch.cuda(), criterion)
                val_loss += loss
                val_pos_loss += pos_loss
                val_atom_loss += atom_loss
                val_distance_loss += distance_loss
                val_rmsd += rmsd
                # val_pbar.set_postfix({'loss': f'{loss:.4f}'})
            val_loss = val_loss/len(val_loader) 
            val_pos_loss = val_pos_loss/len(val_loader)
            val_atom_loss = val_atom_loss/len(val_loader)
            val_distance_loss = val_distance_loss/len(val_loader)
            val_rmsd = val_rmsd/len(val_loader)
            print(f"Val RMSD: {val_rmsd:.4f}", f"Val Loss: {val_loss:.4f}", f"Val Pos Loss: {val_pos_loss:.4f}", f"Val Atom Loss: {val_atom_loss:.4f}", f"Val Distance Loss: {val_distance_loss:.4f}")
        train_loss = train_loss/len(train_loader)
        train_pos_loss = train_pos_loss/len(train_loader)
        train_atom_loss = train_atom_loss/len(train_loader)
        train_distance_loss = train_distance_loss/len(train_loader)
        # act_ratio = act_ratio/len(train_loader)
        act_ratio = 0
        epoch_pbar.set_postfix({'train_loss': f'{train_loss:.4f}', 'pos_loss': f'{train_pos_loss:.4f}', 'atom_loss': f'{train_atom_loss:.4f}', 'distance_loss': f'{train_distance_loss:.4f}', 'act_ratio': f'{act_ratio:.4f}'})
        # print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss/len(train_loader):.4f}, Val Loss: {val_loss/len(val_loader):.4f}")


if __name__ == "__main__":
    torch.manual_seed(42)
    qm9_train_loader, qm9_val_loader, qm9_test_loader = init_dataset()
    fsq_auto, fsq_enc, fsq_dec = init_model()
    optimizer = torch.optim.Adam(fsq_auto.parameters(), lr=1e-4)
    num_epochs = 10000
    train(fsq_auto, qm9_train_loader, qm9_val_loader, optimizer, criterion, num_epochs)
    # save the model    
    torch.save(fsq_auto.state_dict(), "test.pth")