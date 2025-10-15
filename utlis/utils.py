import torch
import torch.utils.data

# Create data loaders for token sequences
class TokenSequenceDataset(torch.utils.data.Dataset):
    def __init__(self, sequences):
        self.sequences = sequences
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        # Input is sequence[:-1], target is sequence[1:]
        input_seq = seq[:-1].clone()
        target_seq = seq[1:].clone()
        
        return input_seq, target_seq

class DiffusionDataset(torch.utils.data.Dataset):
    """Dataset for training diffusion models on token sequences."""
    
    def __init__(self, sequences):
        self.sequences = sequences
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        # For diffusion training, we use the full sequence as target
        # The model will add noise during forward pass
        return seq

def create_token_sequences_from_molecules(fsq_encoder, quantizer, dataloader, max_seq_len=50, levels=(8,5,5,5)):
    """Extract FSQ token sequences from molecules for training the autoregressive model."""
    token_sequences = []
    
    fsq_encoder.eval()
    quantizer.eval()
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.cuda()
            
            # Encode molecules to FSQ tokens
            z_quant, indices = quantizer(fsq_encoder(batch).unsqueeze(0))
            
            # Convert indices to sequences
            # indices shape: (1, num_levels, total_atoms_in_batch)
            indices = indices.squeeze(0).T  # (total_atoms_in_batch, num_levels)
            
            # Convert FSQ codes to flat indices
            flat_indices = indices
            # flat_indices = torch.zeros(indices.shape[0], dtype=torch.long, device=indices.device)
            # multiplier = 1
            # for i, level in enumerate(reversed(levels)):
            #     flat_indices += indices[:, -(i+1)] * multiplier
            #     multiplier *= level
            
            # Split by molecules in the batch
            batch_ptr = batch.ptr if hasattr(batch, 'ptr') else torch.cumsum(batch.num_nodes.squeeze(), dim=0)
            batch_ptr = torch.cat([torch.tensor([0], device=batch_ptr.device), batch_ptr])
            
            for i in range(1,len(batch_ptr) - 1):
                start_idx = batch_ptr[i].item()
                end_idx = batch_ptr[i + 1].item()
                mol_tokens = flat_indices[start_idx:end_idx]
                
                # Pad or truncate to max_seq_len
                if len(mol_tokens) > max_seq_len - 2:  # -2 for SOS/EOS
                    mol_tokens = mol_tokens[:max_seq_len - 2]
                    continue
                    # print(len(mol_tokens))
                    # print(mol_tokens)
                
                # Add SOS and EOS tokens
                vocab_size = 1
                for level in levels:
                    vocab_size *= level
                
                sos_token = vocab_size
                eos_token = vocab_size + 1
                pad_token = vocab_size + 2
                # Create sequence with SOS + tokens + EOS + padding
                sequence = torch.full((max_seq_len,), pad_token, dtype=torch.long)  
                sequence[0] = sos_token
                sequence[1:len(mol_tokens)+1] = mol_tokens
                sequence[len(mol_tokens)+1] = eos_token
                token_sequences.append(sequence)
    
    return torch.stack(token_sequences)
