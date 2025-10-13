"""
ncf.py
--------
Simple Neural Collaborative Filtering (NCF) model using PyTorch.
Combines user and movie embeddings, passes them through MLP layers,
and predicts a single rating value.
"""

import torch
import torch.nn as nn


class NCF(nn.Module):
    
    """Neural Collaborative Filtering model."""

    def __init__(
        self,
        num_users: int,
        num_movies: int,
        embedding_dim: int = 128,
        hidden_layers: list[int] = [128, 64, 32, 16],
        dropout: float = 0.2
    ) -> None:
        super().__init__()

        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.movie_embedding = nn.Embedding(num_movies, embedding_dim)

        layers = []
        input_size = embedding_dim * 2
        for h in hidden_layers:
            layers.append(nn.Linear(input_size, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            input_size = h
        self.mlp = nn.Sequential(*layers)

        self.output = nn.Linear(hidden_layers[-1], 1)


    def forward(
        self,
        user: torch.Tensor,
        movie: torch.Tensor
    ) -> torch.Tensor:

        """
        Forward pass: get embeddings, combine them,
        run through MLP, and output predicted rating.
        """

        user_emb = self.user_embedding(user)
        movie_emb = self.movie_embedding(movie)
        x = torch.cat([user_emb, movie_emb], dim=-1)
        x = self.mlp(x)
        out = self.output(x)
        return out.squeeze()
