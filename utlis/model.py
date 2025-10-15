import math
from typing import Any, Dict, Tuple

import torch
from torch import nn
from torch_geometric.utils import to_dense_batch
from torch_scatter import scatter
from vector_quantize_pytorch import FSQ
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.nn import Module, ModuleList
from .model_utils import *

class DiT_MC_Encoder(nn.Module):
    """Diffusion model with a Transformer backbone.

    Args:
        d_x (int): Input dimension
        d_model (int): Model dimension
        num_layers (int): Number of Transformer layers
        nhead (int): Number of attention heads
        mlp_ratio (float): Ratio of hidden to input dimension in MLP
        class_dropout_prob (float): Probability of dropping class labels for classifier-free guidance
        num_datasets (int): Number of datasets for classifier-free guidance
        num_spacegroups (int): Number of spacegroups for classifier-free guidance
    """

    def __init__(
        self,
        max_num_elements=100,
        d_model: int = 1024,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        activation: str = "gelu",
        dropout: float = 0.0,
        norm_first: bool = True,
        bias: bool = True,
        num_layers: int = 6,
        use_gnn_embedding: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.max_num_elements = max_num_elements
        self.atom_type_embedder = nn.Embedding(max_num_elements, d_model)
        self.pos_embedder = nn.Sequential(
            nn.Linear(3, d_model, bias=False),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.t_embedder = TimestepEmbedder(d_model)

        self.blocks = nn.ModuleList(
            [DiTBlock(d_model, nhead, mlp_ratio=dim_feedforward/d_model) for _ in range(num_layers)]
        )
        self.initialize_weights()
        self.use_gnn_embedding = use_gnn_embedding
        if use_gnn_embedding:
            self.gnn_encoder = MeshGraphNetEncoder(d_model, d_model)

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Forward pass of DiT.

        Args:
            x (torch.Tensor): Input data tensor (B, N, d_in)
            t (torch.Tensor): Time step for each sample (B,)
            dataset_idx (torch.Tensor): Dataset index for each sample (B,)
            spacegroup (torch.Tensor): Spacegroup index for each sample (B,)
            mask (torch.Tensor): True if valid token, False if padding (B, N)
            x_sc (torch.Tensor): Self-conditioning x (B, N, d_in)
        """
        # Positonal embedding
        x = self.atom_type_embedder(batch.atom_types)  # (n, d)

        # Positional embedding
        # x += get_index_embedding(batch.token_idx, self.d_model)
        x += self.pos_embedder(batch.pos)

        print(x.shape)
        x, token_mask = to_dense_batch(x, batch.batch)
        if self.use_gnn_embedding:
            gnn_conditioning, _ = self.gnn_encoder(batch)
        # t = torch.zeros(x.shape[0], device=x.device)
        # t = self.t_embedder(t)  # (B, d)
        # c = t  # (B, 1, d)
        c = gnn_conditioning  # (n, d)
        print(c.shape)
        c, _ = to_dense_batch(c, batch.batch)
        # Transformer blocks
        for block in self.blocks:
            x = block(x, c, ~token_mask)  # (B, N, d)

    
        x = x[token_mask]

        # Return embeddings
        return {
            "x": x,
            "num_atoms": batch.num_nodes,
            "batch": batch.batch,
            "token_idx": batch.token_idx,
        }


class TransformerEncoder(nn.Module):
    """Transformer encoder as part of standard Transformer-based VAEs.

    Args:
        max_num_elements: Maximum number of elements in the dataset
        d_model: Dimension of the model
        nhead: Number of attention heads
        dim_feedforward: Dimension of the feedforward network
        activation: Activation function to use
        dropout: Dropout rate
        norm_first: Whether to use pre-normalization in Transformer blocks
        bias: Whether to use bias
        num_layers: Number of layers
    """

    def __init__(
        self,
        max_num_elements=100,
        d_model: int = 1024,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        activation: str = "gelu",
        dropout: float = 0.0,
        norm_first: bool = True,
        bias: bool = True,
        num_layers: int = 6,
    ):
        super().__init__()

        self.max_num_elements = max_num_elements
        self.d_model = d_model
        self.num_layers = num_layers

        self.atom_type_embedder = nn.Embedding(max_num_elements, d_model)
        self.pos_embedder = nn.Sequential(
            nn.Linear(3, d_model, bias=False),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        # self.frac_coords_embedder = nn.Sequential(
        #     nn.Linear(3, d_model, bias=False),
        #     nn.SiLU(),
        #     nn.Linear(d_model, d_model),
        # )

        activation = {
            "gelu": nn.GELU(approximate="tanh"),
            "relu": nn.ReLU(),
        }[activation]
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                activation=activation,
                dropout=dropout,
                batch_first=True,
                norm_first=norm_first,
                bias=bias,
            ),
            norm=nn.LayerNorm(d_model),
            num_layers=num_layers,
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Args:
            batch: Data object with the following attributes:
                atom_types (torch.Tensor): Atomic numbers of atoms in the batch
                pos (torch.Tensor): Cartesian coordinates of atoms in the batch
                frac_coords (torch.Tensor): Fractional coordinates of atoms in the batch
                cell (torch.Tensor): Lattice vectors of the unit cell
                lattices (torch.Tensor): Lattice parameters of the unit cell (lengths and angles)
                lengths (torch.Tensor): Lengths of the lattice vectors
                angles (torch.Tensor): Angles between the lattice vectors
                num_atoms (torch.Tensor): Number of atoms in the batch
                batch (torch.Tensor): Batch index for each atom
        """
        x = self.atom_type_embedder(batch.atom_types)  # (n, d)
        x += self.pos_embedder(batch.pos)
        # x += self.frac_coords_embedder(batch.frac_coords)

        # Positional embedding
        x += get_index_embedding(batch.token_idx, self.d_model)

        # Convert from PyG batch to dense batch with padding
        x, token_mask = to_dense_batch(x, batch.batch)
        # Transformer forward pass
        x = self.transformer.forward(x, src_key_padding_mask=(~token_mask))
        x = x[token_mask]
        return {
            "x": x,
            "num_atoms": batch.num_nodes,
            "batch": batch.batch,
            "token_idx": batch.token_idx,
        }



def get_index_embedding(indices, emb_dim, max_len=2048):
    """Creates sine / cosine positional embeddings from a prespecified indices.

    Args:
        indices: offsets of size [..., num_tokens] of type integer
        emb_dim: dimension of the embeddings to create
        max_len: maximum length

    Returns:
        positional embedding of shape [..., num_tokens, emb_dim]
    """
    K = torch.arange(emb_dim // 2, device=indices.device)
    pos_embedding_sin = torch.sin(
        indices[..., None] * math.pi / (max_len ** (2 * K[None] / emb_dim))
    ).to(indices.device)
    pos_embedding_cos = torch.cos(
        indices[..., None] * math.pi / (max_len ** (2 * K[None] / emb_dim))
    ).to(indices.device)
    pos_embedding = torch.cat([pos_embedding_sin, pos_embedding_cos], axis=-1)
    return pos_embedding


class TransformerDecoder(nn.Module):
    """Transformer decoder as part of pure Transformer-based VAEs.

    See src/models/encoders/transformer.py for documentation.
    """

    def __init__(
        self,
        max_num_elements=100,
        d_model: int = 1024,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        activation: str = "gelu",
        dropout: float = 0.0,
        norm_first: bool = True,
        bias: bool = True,
        num_layers: int = 6,
    ):
        super().__init__()

        self.max_num_elements = max_num_elements
        self.d_model = d_model
        self.num_layers = num_layers

        activation = {
            "gelu": nn.GELU(approximate="tanh"),
            "relu": nn.ReLU(),
        }[activation]
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                activation=activation,
                dropout=dropout,
                batch_first=True,
                norm_first=norm_first,
                bias=bias,
            ),
            norm=nn.LayerNorm(d_model),
            num_layers=num_layers,
        )

        self.atom_types_head = nn.Linear(d_model, max_num_elements, bias=True)
        self.pos_head = nn.Linear(d_model, 3, bias=False)
        self.frac_coords_head = nn.Linear(d_model, 3, bias=False)
        self.lattice_head = nn.Linear(d_model, 6, bias=False)

    def forward(self, encoded_batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Args:
            encoded_batch: Dict with the following attributes:
                x (torch.Tensor): Encoded batch of atomic environments
                num_atoms (torch.Tensor): Number of atoms in each molecular environment
                batch (torch.Tensor): Batch index for each atom
                token_idx (torch.Tensor): Token index for each atom
        """
        x = encoded_batch["x"]

        # Positional embedding
        x += get_index_embedding(encoded_batch["token_idx"], self.d_model)

        # Convert from PyG batch to dense batch with padding
        x, token_mask = to_dense_batch(x, encoded_batch["batch"])

        # Transformer forward pass
        x = self.transformer.forward(x, src_key_padding_mask=(~token_mask))
        x = x[token_mask]

        # Global pooling: (n, d) -> (bsz, d)
        # x_global = scatter(x, encoded_batch["batch"], dim=0, reduce="mean")

        # Atomic type prediction head
        atom_types_out = self.atom_types_head(x)

        # Lattice lengths and angles prediction head
        # lattices_out = self.lattice_head(x_global)

        # Fractional coordinates prediction head
        # frac_coords_out = self.frac_coords_head(x)

        # Cartesian coordinates prediction head
        pos_out = self.pos_head(x)

        return {
            "atom_types": atom_types_out,
            # "lattices": lattices_out,
            # "lengths": lattices_out[:, :3],
            # "angles": lattices_out[:, 3:],
            # "frac_coords": frac_coords_out,
            "pos": pos_out,
        }

    def generate_molecule(self, encoded_batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Generate a molecule from the encoded batch.
        """
        x = encoded_batch["x"]
        x += get_index_embedding(encoded_batch["token_idx"], self.d_model)
        x, token_mask = to_dense_batch(x, encoded_batch["batch"])
        x = self.transformer.forward(x, src_key_padding_mask=(~token_mask))
        x = x[token_mask]
        atom_types_out = self.atom_types_head(x).argmax(dim=-1)
        pos_out = self.pos_head(x)
        return {
            "atom_types": atom_types_out,
            "pos": pos_out,
        }



QUANTIZE_KLASSES = (FSQ,)

class SimpleFSQAutoEncoder(Module):
    def __init__(
        self,
        encoder,
        quant_conv,
        quantizer,
        post_quant_conv,
        decoder,
    ):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.quantizer = quantizer
        self.quant_conv = quant_conv
        self.post_quant_conv = post_quant_conv

    def forward(
        self,
        batch,
        **kwargs
    ):
        encoded_batch = self.encoder(batch)
        # x = self.quant_conv(encoded_batch["x"])
        # x, indices = self.quantizer(x.unsqueeze(0))
        # encoded_batch["x"] = self.post_quant_conv(x.squeeze(0))
        # encoded_batch["x"] = self.post_quant_conv(x)
        out = self.decoder(encoded_batch)

        return out, None

    def generate_molecule(
        self,
        batch,
        **kwargs
    ):
        encoded_batch = self.encoder(batch)
        x = self.quant_conv(encoded_batch["x"])
        x, indices = self.quantizer(x.unsqueeze(0))
        encoded_batch["x"] = self.post_quant_conv(x.squeeze(0))
        out = self.decoder.generate_molecule(encoded_batch)

        return out

class SimpleFSQEncoder(Module):
    def __init__(self, encoder, quant_conv):
        super().__init__()
        self.encoder = encoder
        self.quant_conv = quant_conv

    def forward(self, batch):
        encoded_batch = self.encoder(batch)
        x = self.quant_conv(encoded_batch["x"])
        return x

class SimpleFSQDecoder(Module):
    def __init__(self, decoder, post_quant_conv):
        super().__init__()
        self.decoder = decoder
        self.post_quant_conv = post_quant_conv

    def forward(self, batch):
        batch['x'] = self.post_quant_conv(batch['x'])
        out = self.decoder(batch)

        return out



class AutoregressiveTransformer(nn.Module):
    """Autoregressive Transformer for generating FSQ token sequences."""
    
    def __init__(
        self,
        vocab_size,  # Total number of FSQ codes (product of levels)
        d_model=384,
        nhead=8,
        num_layers=6,
        dim_feedforward=1024,
        dropout=0.1,
        max_seq_len=50,  # Maximum number of atoms in a molecule
    ):
        super().__init__()
        # special tokens
        self.sos_token = vocab_size  # Start of sequence
        self.eos_token = vocab_size + 1  # End of sequence
        self.pad_token = vocab_size + 2 # padding token
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        
        # Token embeddings + positional embeddings
        self.token_embedding = nn.Embedding(vocab_size + 2 + 1, d_model, padding_idx=self.pad_token)  # +2 for SOS/EOS tokens + 1 for padding
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        
        # Transformer decoder layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Output head
        self.output_head = nn.Linear(d_model, vocab_size + 2)  # +2 for SOS/EOS

        
    def create_causal_mask(self, seq_len, device):
        """Create causal attention mask to prevent looking at future tokens."""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        return mask.bool()
    
    def forward(self, token_sequences, target_sequences=None):
        """
        Args:
            token_sequences: (batch_size, seq_len) - input token sequences
            target_sequences: (batch_size, seq_len) - target sequences for training
        """
        batch_size, seq_len = token_sequences.shape
        device = token_sequences.device
        
        # Token + positional embeddings
        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        tok_emb = self.token_embedding(token_sequences)
        x = tok_emb + self.pos_embedding(positions)
        
        # Create causal mask
        causal_mask = self.create_causal_mask(seq_len, device)
        
        # Empty memory for decoder (we're doing unconditional generation)
        memory = torch.zeros(batch_size, 1, self.d_model, device=device)
        
        # Transformer forward pass
        x = self.transformer(
            tgt=x,
            memory=memory,
            tgt_mask=causal_mask,
        )
        
        # Output logits
        logits = self.output_head(x)
        if target_sequences is not None:
            # Training mode - compute loss
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                target_sequences.reshape(-1),
                ignore_index=self.pad_token  # Ignore padding tokens
            )
            return logits, loss
        
        return logits
    
    @torch.no_grad()
    def generate(self, batch_size=1, max_length=None, temperature=1.0, top_k=None, device='cuda'):
        """Generate token sequences autoregressively."""
        if max_length is None:
            max_length = self.max_seq_len
            
        self.eval()
        
        # Start with SOS token
        sequences = torch.full((batch_size, 1), self.sos_token, device=device, dtype=torch.long)
        
        for _ in range(max_length - 1):
            # Get logits for current sequence
            logits = self.forward(sequences)
            
            # Get logits for next token (last position)
            next_token_logits = logits[:, -1, :] / temperature
            
            # Apply top-k filtering if specified
            if top_k is not None:
                top_k = min(top_k, next_token_logits.size(-1))
                top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                next_token_logits = torch.full_like(next_token_logits, float('-inf'))
                next_token_logits.scatter_(1, top_k_indices, top_k_logits)
            
            # Sample next token
            probs = F.softmax(next_token_logits, dim=-1)
            next_tokens = Categorical(probs).sample()
            
            # Append to sequences
            sequences = torch.cat([sequences, next_tokens.unsqueeze(1)], dim=1)
            
            # Check if all sequences have generated EOS token
            if (next_tokens == self.eos_token).all():
                break
        
        return sequences


class DiffusionLLM(nn.Module):
    """Diffusion-based Language Model using Masked Diffusion Model (MDM) approach."""
    
    def __init__(
        self,
        vocab_size,  # Total number of FSQ codes
        d_model=384,
        nhead=8,
        num_layers=6,
        dim_feedforward=1024,
        dropout=0.1,
        max_seq_len=50,
        num_timesteps=100,  # Number of diffusion timesteps
    ):
        super().__init__()
        
        # special tokens
        self.sos_token = vocab_size
        self.eos_token = vocab_size + 1
        self.pad_token = vocab_size + 2
        self.mask_token = vocab_size + 3

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.num_timesteps = num_timesteps
        
        # Token embeddings + positional embeddings
        self.token_embedding = nn.Embedding(vocab_size + 3 + 1, d_model, padding_idx=self.pad_token)  # +3 for SOS/EOS/MASK tokens + 1 for padding
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        
        # Time step embedding for diffusion
        # self.time_embedding = nn.Sequential(
        #     nn.Linear(1, d_model),
        #     nn.SiLU(),
        #     nn.Linear(d_model, d_model)
        # )
        
        # Transformer encoder layers (bidirectional attention for diffusion)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output head
        self.output_head = nn.Linear(d_model, vocab_size + 2)  # +2 for SOS/EOS (no MASK in output)
        

        
    def get_timestep_embedding(self, timesteps):
        """Convert timesteps to embeddings."""
        return self.time_embedding(timesteps.float().unsqueeze(-1))
    
    def add_noise(self, input_ids, timesteps):
        """Add noise by randomly masking tokens based on timestep."""
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # For each timestep, determine masking probability
        # t=0: no masking, t=1: full masking
        mask_probs = timesteps.unsqueeze(-1)  # (batch_size, 1)
        
        # Create random mask based on timestep
        random_mask = torch.rand(batch_size, seq_len, device=device) < mask_probs
        
        # Don't mask special tokens (SOS, EOS, PAD)
        special_token_mask = (input_ids == self.sos_token) | (input_ids == self.eos_token) | (input_ids == self.pad_token)
        random_mask = random_mask & ~special_token_mask
        # Apply masking
        noised_input_ids = input_ids.clone()
        noised_input_ids[random_mask] = self.mask_token

        return noised_input_ids, random_mask
    
    def forward(self, input_ids, timesteps=None, target_ids=None):
        """
        Forward pass for diffusion model.
        
        Args:
            input_ids: (batch_size, seq_len) - input token sequences
            timesteps: (batch_size,) - diffusion timesteps
            target_ids: (batch_size, seq_len) - target sequences for training
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # If timesteps not provided, sample random timesteps for training
        if timesteps is None:
            timesteps = torch.rand(batch_size, device=device)
        
        # Add noise during training
        if target_ids is not None:
            noised_input_ids, mask_positions = self.add_noise(target_ids, timesteps)
        else:
            noised_input_ids = input_ids
            mask_positions = (input_ids == self.mask_token)
        
        # Token embeddings
        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        token_emb = self.token_embedding(noised_input_ids)
        pos_emb = self.pos_embedding(positions)
        
        # Time embedding
        # time_emb = self.get_timestep_embedding(timesteps)  # (batch_size, d_model)
        # time_emb = time_emb.unsqueeze(1).expand(-1, seq_len, -1)  # (batch_size, seq_len, d_model)
        
        # Combine embeddings
        # x = token_emb + pos_emb + time_emb
        x = token_emb + pos_emb
        
        # Create padding mask (True for padding tokens)
        padding_mask = (noised_input_ids == self.pad_token)
        # Transformer forward pass (bidirectional attention)
        x = self.transformer(x, src_key_padding_mask=padding_mask)
        
        # Output logits
        logits = self.output_head(x)
        
        if target_ids is not None:
            # Compute loss only on masked positions
            loss_mask = mask_positions
            # Flatten for loss computation
            logits_flat = logits.view(-1, logits.size(-1))
            targets_flat = target_ids.view(-1)
            loss_mask_flat = loss_mask.view(-1)
            
            # Apply mask to targets and logits
            masked_logits = logits_flat[loss_mask_flat]
            masked_targets = targets_flat[loss_mask_flat]
            
            if masked_targets.numel() > 0:
                loss = F.cross_entropy(masked_logits, masked_targets)
            else:
                loss = torch.tensor(0.0, device=device, requires_grad=True)
            
            return logits, loss
        
        return logits
    
    def sample_step(self, x, t, temperature=1.0, top_k=None):
        """Single denoising step during generation."""
        batch_size = x.shape[0]
        timesteps = torch.full((batch_size,), t, device=x.device)
        
        with torch.no_grad():
            logits = self.forward(x, timesteps)
            
            # Apply temperature
            logits = logits / temperature
            
            # Apply top-k filtering if specified
            if top_k is not None:
                top_k = min(top_k, logits.size(-1))
                top_k_logits, top_k_indices = torch.topk(logits, top_k, dim=-1)
                filtered_logits = torch.full_like(logits, float('-inf'))
                filtered_logits.scatter_(-1, top_k_indices, top_k_logits)
                logits = filtered_logits
            
            # Sample from logits
            probs = F.softmax(logits, dim=-1)
            sampled_tokens = Categorical(probs).sample()
            
            return sampled_tokens
    
    @torch.no_grad()
    def generate(self, batch_size=1, max_length=None, num_steps=20, temperature=1.0, top_k=None, device='cuda'):
        """Generate token sequences using diffusion sampling."""
        if max_length is None:
            max_length = self.max_seq_len
            
        self.eval()
        
        # Start with all mask tokens
        x = torch.full((batch_size, max_length), self.mask_token, device=device, dtype=torch.long)
        
        # Set SOS token at the beginning and EOS token at the end
        x[:, 0] = self.sos_token
        x[:, -1] = self.eos_token
        # Diffusion sampling process
        timesteps = torch.linspace(1.0, 0.0, num_steps + 1)
        
        for i in range(num_steps):
            t = timesteps[i].item()
            
            # Find positions that are still masked
            mask_positions = (x == self.mask_token)
            
            if not mask_positions.any():
                break
            
            # Sample tokens for current timestep
            sampled_tokens = self.sample_step(x, t, temperature, top_k)
            
            # Determine how many tokens to unmask at this step
            # Progressive unmasking: more tokens unmasked as we approach t=0
            unmask_ratio = (num_steps - i) / num_steps
            num_to_unmask = int(mask_positions.sum().item() * (1 - unmask_ratio) / num_steps)
            
            if num_to_unmask > 0:
                # Select positions to unmask (can use confidence-based selection)
                # For simplicity, we'll unmask randomly
                for b in range(batch_size):
                    batch_mask_positions = mask_positions[b].nonzero(as_tuple=False).flatten()
                    if len(batch_mask_positions) > 0:
                        num_to_unmask_batch = min(num_to_unmask, len(batch_mask_positions))
                        if num_to_unmask_batch > 0:
                            unmask_indices = batch_mask_positions[torch.randperm(len(batch_mask_positions))[:num_to_unmask_batch]]
                            x[b, unmask_indices] = sampled_tokens[b, unmask_indices]
        
        # Final pass: unmask all remaining tokens
        final_mask = (x == self.mask_token)
        if final_mask.any():
            final_tokens = self.sample_step(x, 0.0, temperature, top_k)
            x[final_mask] = final_tokens[final_mask]
        
        return x


class FSQGenerator(nn.Module):
    """Complete generation pipeline: autoregressive model + FSQ decoder."""
    
    def __init__(self, generative_model, fsq_quantizer, fsq_decoder, levels, generative_model_type='ar'):
        super().__init__()
        self.generative_model = generative_model
        self.quantizer = fsq_quantizer
        self.decoder = fsq_decoder
        self.levels = levels
        self.generative_model_type = generative_model_type
        # Calculate vocab size from FSQ levels
        self.vocab_size = 1
        for level in levels:
            self.vocab_size *= level
    
    def indices_to_fsq_codes(self, indices):
        """Convert flat indices back to FSQ codes."""
        batch_size, seq_len = indices.shape
        
        # Convert flat indices to multi-dimensional FSQ codes
        codes = self.quantizer.indices_to_codes(indices)
        
        return codes
    
    @torch.no_grad()
    def generate_molecules(self, batch_size=1, max_length=9, temperature=1.0, top_k=50):
        """Generate new molecules."""
        self.eval()
        
        # Generate token sequences
        if self.generative_model_type == 'ar':
            token_sequences = self.generative_model.generate(
                batch_size=batch_size,
                max_length=max_length,
                temperature=temperature,
                top_k=top_k
            )
        elif self.generative_model_type == 'diffusion':
            token_sequences = self.generative_model.generate(
                batch_size=batch_size,
                max_length=max_length,
                temperature=temperature,
                top_k=top_k
            )
        else:
            raise ValueError(f"Invalid generative model type: {self.generative_model_type}")
        
        molecules = []
        
        for seq in token_sequences:
            # Remove SOS/EOS tokens and filter valid tokens
            valid_tokens = []
            if self.generative_model_type == 'ar':
                for token in seq:
                    if token == self.generative_model.sos_token:
                        continue
                    elif token == self.generative_model.eos_token:
                        break
                    elif token < self.vocab_size:
                        valid_tokens.append(token)
                
                if len(valid_tokens) == 0:
                    continue
            elif self.generative_model_type == 'diffusion':
                for token in seq:
                    if token < self.vocab_size:
                        valid_tokens.append(token)
                
                if len(valid_tokens) == 0:
                    continue
            
            # Convert to FSQ codes
            token_tensor = torch.tensor(valid_tokens, device=seq.device).unsqueeze(0)
            fsq_codes = self.indices_to_fsq_codes(token_tensor)
            print(fsq_codes.shape)
            # Create a mock encoded batch for the decoder
            # Note: This is a simplified version - you might need to adjust based on your decoder's expectations
            num_atoms = len(valid_tokens)
            encoded_batch = {
                'x': fsq_codes.squeeze(0),  # (seq_len, d_model)
                'batch': torch.zeros(num_atoms, dtype=torch.long, device=seq.device),
                'token_idx': torch.arange(num_atoms, device=seq.device),
                'num_atoms': torch.tensor([num_atoms], device=seq.device)
            }
            
            # Decode to molecular structure
            decoded_output = self.decoder(encoded_batch)
            
            molecules.append({
                'token_sequence': valid_tokens,
                'fsq_codes': fsq_codes.squeeze(0),
                'atom_types': decoded_output['atom_types'],
                'pos': decoded_output['pos'],
                'num_atoms': num_atoms
            })
        
        return molecules
