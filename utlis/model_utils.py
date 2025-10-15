"""Copyright (c) Meta Platforms, Inc. and affiliates."""

import math
from typing import Any, Dict, Tuple

import torch
from torch import nn
from torch_geometric.utils import to_dense_batch
from torch_scatter import scatter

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


#################################################################################
#               Embedding Layers for Timesteps and Class Labels                 #
#################################################################################


class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations."""

    def __init__(self, hidden_dim, frequency_embedding_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_dim, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
        )
        self.frequency_embedding_dim = frequency_embedding_dim

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_dim)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """Embeds class labels into vector representations.

    Also handles label dropout for classifier-free guidance.
    """

    def __init__(self, num_classes, hidden_dim, dropout_prob):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + use_cfg_embedding, hidden_dim)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels, force_drop_ids=None):
        """Drops labels to enable classifier-free guidance."""
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, 0, labels)
        # NOTE: 0 is the label for the null class
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        embeddings = self.embedding_table(labels)
        return embeddings


def get_pos_embedding(indices, emb_dim, max_len=2048):
    """Creates sine / cosine poDiTional embeddings from a prespecified indices.

    Args:
        indices: offsets of size [..., num_tokens] of type integer
        emb_dim: embedding dimension
        max_len: maximum length

    Returns:
        poDiTional embedding of shape [..., num_tokens, emb_dim]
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


#################################################################################
#                               Transformer blocks                              #
#################################################################################


class Mlp(nn.Module):
    """MLP as used in Vision Transformer, MLP-Mixer and related networks."""

    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        norm_layer=None,
        bias=True,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.norm = norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x

#################################################################################
#                                 Core DiT Model                                #
#################################################################################


def modulate(x, shift, scale):
    # TODO this is global modulation; explore per-token modulation
    return x * (1 + scale) + shift


class DiTBlock(nn.Module):
    """A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning."""

    def __init__(self, hidden_dim, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            hidden_dim, num_heads=num_heads, dropout=0, bias=True, batch_first=True
        )
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_dim * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(
            in_features=hidden_dim, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_dim, 6 * hidden_dim, bias=True)
        )

    def forward(self, x, c, mask):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(
            c
        ).chunk(6, dim=2)
        _x = modulate(self.norm1(x), shift_msa, scale_msa)
        x = (
            x
            + gate_msa
            * self.attn(_x, _x, _x, key_padding_mask=mask, need_weights=False)[0]
        )
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from torch_scatter import scatter_add


def get_activation_fn(activation_fn: str):
    """Get activation module by name for use in nn.Sequential."""
    if activation_fn == 'silu':
        return nn.SiLU()
    elif activation_fn == 'gelu':
        return nn.GELU()
    elif activation_fn == 'relu':
        return nn.ReLU()
    elif activation_fn == 'tanh':
        return nn.Tanh()
    elif activation_fn == 'sigmoid':
        return nn.Sigmoid()
    else:
        return nn.SiLU()  # default



class MLP(nn.Module):
    def __init__(self, input_dim, num_features, num_layers=2, activation_fn="silu", use_bias=True):
        super().__init__()
        self.layers = nn.ModuleList()
        self.activation = getattr(F, activation_fn) if hasattr(F, activation_fn) else F.silu

        hidden_dim = num_features
        for i in range(num_layers - 1):
            self.layers.append(nn.Linear(input_dim, hidden_dim, bias=use_bias))
            self.layers.append(nn.Linear(hidden_dim, hidden_dim, bias=use_bias))


    def forward(self, x):
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x)
            x = self.activation(x)
        return self.layers[-1](x)

        
# stub for promote_to_e3x
def promote_to_e3x(x):
    return x


class NodeAttributeEmbedding(nn.Module):
    def __init__(self, input_dim, num_features, activation_fn="silu"):
        super().__init__()
        self.mlp = MLP(input_dim=input_dim, num_layers=2, num_features=num_features, activation_fn=activation_fn)
        self.norm = nn.LayerNorm(num_features)

    def forward(self, batch, **kwargs):
        node_attributes = batch.node_attr  # (num_nodes, node_attr_dim)
        features_nodes = self.mlp(node_attributes)
        features_nodes = self.norm(features_nodes)
        return promote_to_e3x(features_nodes)  # (num_nodes, 1, 1, num_features)


class EdgeAttributeEmbedding(nn.Module):
    def __init__(self, input_dim, num_features, activation_fn="silu"):
        super().__init__()
        self.mlp = MLP(input_dim=input_dim, num_layers=2, num_features=num_features, activation_fn=activation_fn)
        self.norm = nn.LayerNorm(num_features)

    def forward(self, batch, **kwargs):
        edge_attributes = batch.edge_attr  # (num_edges, edge_attr_dim)
        features_edges = self.mlp(edge_attributes)
        features_edges = self.norm(features_edges)
        return promote_to_e3x(features_edges)  # (num_edges, 1, 1, num_features)


class MeshGraphNetLayer(nn.Module):
    def __init__(self, num_edge_features, num_node_features, activation_fn="silu"):
        super().__init__()
        self.num_edge_features = num_edge_features
        self.num_node_features = num_node_features
        self.node_embedding = NodeAttributeEmbedding(input_dim=num_node_features, num_features=num_node_features, activation_fn=activation_fn)
        self.edge_embedding = EdgeAttributeEmbedding(input_dim=num_edge_features, num_features=num_edge_features, activation_fn=activation_fn)

        self.edge_mlp = MLP(input_dim=num_edge_features * 3, num_features=num_edge_features, num_layers=2, activation_fn=activation_fn)
        self.node_mlp = MLP(input_dim=num_node_features * 2, num_features=num_node_features, num_layers=2, activation_fn=activation_fn)

        self.edge_norm = nn.LayerNorm(num_edge_features * 3)  # senders + receivers + edges
        self.node_norm = nn.LayerNorm(num_node_features * 2)
        # node_norm input dim is unknown upfront (nodes + aggregated edges), so we'll apply dynamically

    def forward(self, node_features, edge_features, edge_index):
        # sender/receiver features
        print(edge_index.max())
        sender_features = node_features[edge_index[0]]
        receiver_features = node_features[edge_index[1]]

        edge_input = torch.cat([sender_features, receiver_features, edge_features], dim=-1)
        edge_features = self.edge_mlp(self.edge_norm(edge_input))

        num_nodes = node_features.size(0)
        agg_edges = scatter_add(edge_features, edge_index[1], dim=0, dim_size=num_nodes)

        node_input = torch.cat([node_features, agg_edges], dim=-1)
        node_features = self.node_mlp(self.node_norm(node_input))

        return node_features, edge_features

class MeshGraphNetEncoder(nn.Module):
    def __init__(self, num_edge_features, num_node_features, num_layers=2, activation_fn="silu"):
        super().__init__()
        self.num_edge_features = num_edge_features
        self.num_node_features = num_node_features
        self.node_embedding = NodeAttributeEmbedding(input_dim=11, num_features=num_node_features, activation_fn=activation_fn)
        self.edge_embedding = EdgeAttributeEmbedding(input_dim=4, num_features=num_edge_features, activation_fn=activation_fn)
        self.layers = nn.ModuleList([MeshGraphNetLayer(num_edge_features, num_node_features, activation_fn=activation_fn) for _ in range(num_layers)])

    def forward(self, batch):
        node_features = self.node_embedding(batch)
        edge_features = self.edge_embedding(batch)
        for layer in self.layers:
            node_features, edge_features = layer(node_features, edge_features, batch.edge_index)
        return node_features, edge_features
