import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from torch_geometric.nn import GATConv
except ImportError:
    pass # Handle inside forward or setup

class CAGNN(nn.Module):
    def __init__(self, num_pois, num_cats, config):
        super(CAGNN, self).__init__()
        dim = config.EMBED_DIM
        
        self.poi_emb = nn.Embedding(num_pois, dim, padding_idx=0)
        self.cat_emb = nn.Embedding(num_cats, dim, padding_idx=0)
        self.hour_emb = nn.Embedding(24, dim)
        self.pos_enc = nn.Parameter(torch.randn(1, 100, dim))
        
        self.edge_proj = nn.Linear(2, dim)
        self.gnn1 = GATConv(dim, dim, heads=2, concat=False, edge_dim=dim, dropout=config.DROPOUT)
        self.gnn2 = GATConv(dim, dim, heads=1, concat=False, edge_dim=dim, dropout=config.DROPOUT)
        
        enc_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=4, dim_feedforward=512, 
                                               dropout=config.DROPOUT, batch_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        
        self.gate = nn.Linear(dim * 2, dim)
        self.fc_out = nn.Linear(dim, num_pois)
        self.dropout = nn.Dropout(config.DROPOUT)

    def forward(self, poi_seq, hour_seq, poi_cats, edge_index, edge_attr):
        # Graph
        x_graph = self.poi_emb.weight + self.cat_emb(poi_cats)
        edge_feat = self.edge_proj(edge_attr)
        
        gnn_out = F.elu(self.gnn1(x_graph, edge_index, edge_attr=edge_feat))
        gnn_out = self.gnn2(gnn_out, edge_index, edge_attr=edge_feat)
        batch_graph = gnn_out[poi_seq]
        
        # Sequence
        batch_cats = poi_cats[poi_seq]
        seq_emb = self.poi_emb(poi_seq) + self.cat_emb(batch_cats) + self.hour_emb(hour_seq)
        seq_emb += self.pos_enc[:, :poi_seq.size(1), :]
        
        batch_seq = self.transformer(seq_emb, src_key_padding_mask=(poi_seq==0))
        
        # Fusion
        gate = torch.sigmoid(self.gate(torch.cat([batch_seq, batch_graph], dim=-1)))
        final = gate * batch_seq + (1 - gate) * batch_graph
        
        return self.fc_out(self.dropout(final[:, -1, :]))