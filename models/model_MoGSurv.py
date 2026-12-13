# MoGSurv model.


import numpy as np
# from x_transformers import CrossAttender

import torch
import torch.nn as nn
from einops import reduce
from torch.nn import functional as F


# from x_transformers import Encoder
from models.layers.cross_attention import FeedForward, MMAttentionLayer, SimpleAttention, GatedAttention
import pdb
import math
import pandas as pd
from transformers import AutoModel



def exists(val):
    return val is not None

def SNN_Block(dim1, dim2, dropout=0.25):
    r"""
    Multilayer Reception Block w/ Self-Normalization (Linear + ELU + Alpha Dropout)

    args:
        dim1 (int): Dimension of input features
        dim2 (int): Dimension of output features
        dropout (float): Dropout rate
    """
    return nn.Sequential(
            nn.Linear(dim1, dim2),
            nn.ELU(),
            nn.AlphaDropout(p=dropout, inplace=False))

class Adapter(nn.Module):  # 定义嵌入的 FFN 结构对将基因特征嵌入病理特征
    def __init__(
            self,
            in_features=768,
            hidden_dim=8,
    ):
        super().__init__()
        if hidden_dim > 0:
            self.fc1 = nn.Linear(in_features, hidden_dim, bias=False)
            self.fc2 = nn.Linear(hidden_dim, in_features, bias=False)
            self.hidden_dim = hidden_dim
            nn.init.zeros_(self.fc2.weight)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, gene_weight):
        if gene_weight is not None:
            x = x @ (gene_weight[0] + gene_weight[1]).permute(0, 2, 1)
            x = self.dropout(F.silu(x))
            x = x @ (gene_weight[0] + gene_weight[2])
        else:
            x = self.fc1(x)
            x = self.dropout(F.gelu(x))
            x = self.fc2(x)
        return x


class MoGSurv(nn.Module):
    def __init__(
        self, 
        omic_sizes=[100, 200, 300, 400, 500, 600],
        methy_sizes=[100, 200, 300, 400, 500],
        mirna_sizes=[100, 200, 300, 400, 500],
        wsi_embedding_dim=768,
        dropout=0.1,
        num_classes=4,
        wsi_projection_dim=256,
        omic_names = [],
        ):
        super(MoGSurv, self).__init__()

        #---> general props
        self.num_pathways = len(omic_sizes)
        self.dropout = dropout

        #---> omics preprocessing for captum
        if omic_names != []:
            self.omic_names = omic_names
            all_gene_names = []
            for group in omic_names:
                all_gene_names.append(group)
            all_gene_names = np.asarray(all_gene_names)
            all_gene_names = np.concatenate(all_gene_names)
            all_gene_names = np.unique(all_gene_names)
            all_gene_names = list(all_gene_names)
            self.all_gene_names = all_gene_names

        #---> wsi props
        self.wsi_embedding_dim = wsi_embedding_dim
        self.wsi_projection_dim = wsi_projection_dim

        self.wsi_projection_net = nn.Sequential(
            nn.Linear(self.wsi_embedding_dim, self.wsi_projection_dim),
        )

        #---> omics props
        sig_networks = self.init_per_path_model(omic_sizes)
        self.sig_networks = nn.ModuleList([sig_block for sig_block in sig_networks])
        
        #---> cross attention props
        self.identity = nn.Identity() # use this layer to calculate ig
                
        #---> init adapter
        self.adapter_mlp = Adapter(in_features=self.wsi_projection_dim, hidden_dim=8)  # hidden_dim is default
        self.adapter_emb1 = nn.Parameter(torch.randn(1, 64+331, self.wsi_projection_dim) * 0.02)  # gene token size + learnable token size
        self.adapter_emb2 = nn.Parameter(torch.zeros(1, 64+331, self.wsi_projection_dim))
        # self.adapter_proj = Projector(1024, params.hidden_proj, params.dim).float()  # 后面要乘 0.1

        self.omic_feed_forward = nn.Sequential(
                                nn.Linear(self.wsi_projection_dim // 2, self.wsi_embedding_dim),
                                nn.GELU(),
                                nn.Dropout(dropout),)

        #---> logits props 
        self.num_classes = num_classes

        # feed forward for different features
        self.mrna_feed_forward = FeedForward(self.wsi_projection_dim, dropout=dropout)

        self.layer_norm = nn.LayerNorm(self.wsi_projection_dim)
        
        self.GatedAttention = GatedAttention(self.wsi_projection_dim, self.wsi_projection_dim // 4, dropout=dropout)
        
        self.Gene_GatedAttention = GatedAttention(self.wsi_projection_dim, self.wsi_projection_dim // 4, dropout=dropout)
        # when both top and bottom blocks 
        self.to_logits = nn.Sequential(
                nn.Linear(self.wsi_projection_dim // 4, int(self.wsi_projection_dim // 4)),
                nn.ReLU(),
                nn.Linear(int(self.wsi_projection_dim // 4), self.num_classes)
            )
        
        self.to_logits_gene = nn.Sequential(
                nn.Linear(self.wsi_projection_dim // 4, int(self.wsi_projection_dim // 4)),
                nn.ReLU(),
                nn.Linear(int(self.wsi_projection_dim // 4), self.num_classes)
            )
        
    def init_per_path_model(self, omic_sizes):
        hidden = [256, 256]
        sig_networks = []
        for input_dim in omic_sizes:
            fc_omic = [SNN_Block(dim1=input_dim, dim2=hidden[0])]
            for i, _ in enumerate(hidden[1:]):
                fc_omic.append(SNN_Block(dim1=hidden[i], dim2=hidden[i+1], dropout=0.25))
            sig_networks.append(nn.Sequential(*fc_omic))
        return sig_networks
            
        
    def forward(self, **kwargs):

        wsi = kwargs['x_path']
        coords = kwargs['coords']
        
        x_omic = [kwargs['x_rna%d' % i] for i in range(1,self.num_pathways+1)]

        mask = None
        return_attn = kwargs["return_attn"]
                
        #---> get pathway embeddings 
        h_omic = [self.sig_networks[idx].forward(sig_feat.float()) for idx, sig_feat in enumerate(x_omic)]  ### each omic signature goes through it's own FC layer
        
        h_omic_bag = torch.stack(h_omic).unsqueeze(0) ### omic embeddings are stacked (to be used in co-attention)        
        mrna_embed = h_omic_bag
        
        #---> feedforward and layer norm
        mrna_embed = self.mrna_feed_forward(mrna_embed)
        #--> gene specific attention and prediction
        mrna_embed = self.layer_norm(mrna_embed)
        _, gene_embedding = self.Gene_GatedAttention(mrna_embed)
        logits_gene = self.to_logits_gene(gene_embedding)
        
        mrna_embed = mrna_embed * 0.01  # scal for the memory space

        # ---> modify titan
        wsi_embed = self.wsi_projection_net(wsi)
        
        # ---> FFN to memory the feature of gene
        mrna_embed = torch.cat([mrna_embed, torch.zeros(mrna_embed.size(0), 
                                                        self.adapter_emb1.size(1)-mrna_embed.size(1),
                                                        mrna_embed.size(2)).to(mrna_embed.device)], dim=1)
        wsi_embed = wsi_embed + self.adapter_mlp(wsi_embed, [mrna_embed, self.adapter_emb1, self.adapter_emb2])  # 残差网络的形式；
        
        # final aggregation                        
        final_attn, final_embedding = self.GatedAttention(wsi_embed)
        final_embedding = final_embedding.unsqueeze(0)

        #---> get logits
        logits = self.to_logits(final_embedding)
        total_logits = logits + 0.2 * logits_gene
        
        if return_attn:
            return [total_logits, logits, logits_gene], [final_attn]
        else:
            return [total_logits, logits, logits_gene]
        
