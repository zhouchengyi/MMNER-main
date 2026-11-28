import torch
import torch.nn as nn
import torch.nn.functional as F


class DisCrossAttention(nn.Module):
    def __init__(self, embed_dim, dropout=0.):
        super(DisCrossAttention, self).__init__()

        self.embed_dim = embed_dim
        self.dropout = dropout

        self.modality_encoder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.ReLU(),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Sigmoid(),
        )

        self.task_encoder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 3),
            nn.ReLU(),
            nn.Linear(embed_dim * 3, embed_dim),
            nn.Sigmoid(),
        )

        self.q_in_proj = nn.Linear(embed_dim, embed_dim)
        self.k_in_proj = nn.Linear(embed_dim, embed_dim)
        self.v_in_proj = nn.Linear(embed_dim, embed_dim)

        # self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        u = self.modality_encoder(x)
        r = self.task_encoder(x)

        uq = self.q_in_proj(u)
        uk = self.k_in_proj(u)
        uv = self.v_in_proj(u)

        rq = self.q_in_proj(r)
        rk = self.k_in_proj(r)
        rv = self.v_in_proj(r)

        sigma_u = torch.einsum('bgi,bgj->bgij', uq, rk)
        sigma_u = torch.softmax(sigma_u, dim=3)
        sigma_u = F.dropout(sigma_u, p=self.dropout, training=self.training)
        ru = torch.einsum('bgii,bgi->bgi', sigma_u, rv)
        r_star = torch.einsum('bgii,bgi->bgi', 1 - sigma_u, rv)

        sigma_r = torch.einsum('bgi,bgj->bgij', rq, uk)
        sigma_r = torch.softmax(sigma_r, dim=3)
        sigma_r = F.dropout(sigma_r, p=self.dropout, training=self.training)
        ur = torch.einsum('bgii,bgi->bgi', sigma_r, uv)
        u_star = torch.einsum('bgii,bgi->bgi', 1 - sigma_r, uv)

        ru = (ru + ur) / 2.0

        return r_star, ru, u_star
