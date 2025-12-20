import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax

class AdaAtt(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super(AdaAtt, self).__init__()
        # ورودی کانتکت شده: [Feature_i || Feature_j] -> 2 * input_dim
        self.w = nn.Linear(input_dim * 2, hidden_dim)
        self.a = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, x_i, x_j):
        cat_feat = torch.cat([x_i, x_j], dim=-1)
        out = F.relu(self.w(cat_feat))
        return F.softplus(self.a(out)) 

class ContextAdaptiveGAT(MessagePassing):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super(ContextAdaptiveGAT, self).__init__(aggr='add', node_dim=0)
        self.dropout = dropout

        # GAT Weights
        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        self.att_src = nn.Parameter(torch.Tensor(1, out_channels))
        self.att_dst = nn.Parameter(torch.Tensor(1, out_channels))

        # AdaAtt Modules
        self.ada_cat = AdaAtt(in_channels)
        self.ada_dist = AdaAtt(in_channels)
        self.ada_time = AdaAtt(in_channels)

        # Betas
        self.beta_c = nn.Parameter(torch.tensor(0.33))
        self.beta_d = nn.Parameter(torch.tensor(0.33))
        self.beta_t = nn.Parameter(torch.tensor(0.33))

        self.leaky_relu = nn.LeakyReLU(0.2)
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(self, x, edge_index, cat_emb, d_emb_src, d_emb_dst, time_emb):
        h = self.lin(x)
        # ما ds (توزیع مبدا) و dd (توزیع مقصد) را پاس می‌دهیم
        return self.propagate(edge_index, x=h, 
                              c=cat_emb, 
                              ds=d_emb_src, dd=d_emb_dst, 
                              t=time_emb)

    # <--- تغییر مهم در خط زیر: ورودی‌ها باید ds_j و dd_i باشند --->
    def message(self, x_i, x_j, c_i, c_j, ds_j, dd_i, t_i, t_j, index, ptr, size_i):
        # 1. Standard GAT
        alpha_gat = (x_i * self.att_dst).sum(dim=-1) + (x_j * self.att_src).sum(dim=-1)
        alpha_gat = self.leaky_relu(alpha_gat)

        # 2. Context Adaptive
        alpha_c = self.ada_cat(c_i, c_j).squeeze(-1)
        
        # Spatial Logic:
        # ds_j: توزیع "مبدأ بودن"ِ نودِ همسایه (وقتی از همسایه حرکت می‌کنیم)
        # dd_i: توزیع "مقصد بودن"ِ نودِ مرکزی (وقتی به مرکز می‌رسیم)
        # این دقیقاً تطابق فضایی حرکت از j به i را می‌سنجد.
        alpha_d = self.ada_dist(ds_j, dd_i).squeeze(-1) 
        
        alpha_t = self.ada_time(t_i, t_j).squeeze(-1)

        # 3. Combine
        context = torch.exp(-self.beta_c * alpha_c) * \
                  torch.exp(-self.beta_d * alpha_d) * \
                  torch.exp(-self.beta_t * alpha_t)
        
        final_score = self.leaky_relu(alpha_gat * context)
        alpha = softmax(final_score, index, ptr, size_i)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        return x_j * alpha.unsqueeze(-1)


class CAGNN(nn.Module):
    def __init__(self, num_pois, num_cats, num_users, config):
        super(CAGNN, self).__init__()
        dim = config.EMBED_DIM
        
        # Embeddings
        self.poi_emb = nn.Embedding(num_pois, dim, padding_idx=0)
        self.cat_emb = nn.Embedding(num_cats, dim, padding_idx=0)
        self.hour_emb = nn.Embedding(24, dim)
        self.user_emb = nn.Embedding(num_users, dim) 
        
        # Context Transformation
        self.dist_trans_mat = nn.Linear(10, dim, bias=False) 
        self.time_trans_mat = nn.Linear(24, dim, bias=False) 

        # GNN Layers
        num_gnn_layers = getattr(config, 'GNN_LAYERS', 2)
        self.gnn_layers = nn.ModuleList([
            ContextAdaptiveGAT(dim, dim, dropout=config.DROPOUT)
            for _ in range(num_gnn_layers)
        ])
        
        # Transformer
        trans_input_dim = dim * 3 
        num_trans_layers = getattr(config, 'TRANS_LAYERS', 2)
        
        enc_layer = nn.TransformerEncoderLayer(d_model=trans_input_dim, nhead=4, 
                                               dim_feedforward=512, dropout=config.DROPOUT, 
                                               batch_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_trans_layers)
        
        self.seq_proj = nn.Linear(trans_input_dim, dim)
        
        self.fc_out = nn.Linear(dim, num_pois)
        self.dropout = nn.Dropout(config.DROPOUT)

    def forward(self, poi_seq, hour_seq, user_idx, poi_cats, edge_index, 
                poi_time_dist, poi_dist_src, poi_dist_dst):
        
        # --- 1. Graph Branch ---
        c_emb = self.cat_emb(poi_cats)
        d_emb_src = self.dist_trans_mat(poi_dist_src)
        d_emb_dst = self.dist_trans_mat(poi_dist_dst)
        t_emb = self.time_trans_mat(poi_time_dist) 
        
        x = self.poi_emb.weight + c_emb 

        h_curr = x
        h_accum = []
        for gnn in self.gnn_layers:
            h_new = gnn(h_curr, edge_index, c_emb, d_emb_src, d_emb_dst, t_emb)
            h_new = F.elu(h_new)
            h_curr = h_new
            h_accum.append(h_curr)
        
        hg = torch.stack(h_accum).mean(dim=0)
        batch_graph = hg[poi_seq]
        
        # --- 2. Sequential Branch ---
        batch_cats = poi_cats[poi_seq]
        
        u_e = self.user_emb(user_idx).unsqueeze(1).expand(-1, poi_seq.size(1), -1)
        v_e = self.poi_emb(poi_seq)
        t_e = self.hour_emb(hour_seq)
        
        seq_input = torch.cat([u_e, v_e, t_e], dim=-1)
        
        padding_mask = (poi_seq == 0)
        batch_seq_raw = self.transformer(seq_input, src_key_padding_mask=padding_mask)
        
        batch_seq = self.seq_proj(batch_seq_raw) 
        
        # --- 3. Output ---
        last_item = batch_seq[:, -1, :]
        logits = self.fc_out(self.dropout(last_item))
        
        return logits, batch_seq, batch_graph