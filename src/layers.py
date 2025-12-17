import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax

class AdaAtt(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super(AdaAtt, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x_i, x_j):
        # اطمینان از دوبعدی بودن ورودی‌ها (E, D)
        if x_i.dim() == 1: x_i = x_i.view(-1, 1)
        if x_j.dim() == 1: x_j = x_j.view(-1, 1)
            
        cat_feat = torch.cat([x_i, x_j], dim=-1)
        alpha = self.mlp(cat_feat)
        return alpha

class ContextAdaptiveGAT(MessagePassing):
    def __init__(self, in_channels, out_channels, 
                 num_cats, time_dim=24, dist_dim=10, 
                 dropout=0.1):
        super(ContextAdaptiveGAT, self).__init__(aggr='add', flow='source_to_target')
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        self.att_vec = nn.Parameter(torch.Tensor(1, 2 * out_channels))
        
        self.cat_embed = nn.Embedding(num_cats, out_channels)
        self.ada_att_cat = AdaAtt(out_channels)
        self.ada_att_time = AdaAtt(time_dim)
        self.ada_att_dist = AdaAtt(dist_dim)
        
        self.betas = nn.Parameter(torch.Tensor(3)) 
        self.dropout = dropout
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att_vec)
        nn.init.constant_(self.betas, 1.0)

    def forward(self, x, edge_index, poi_cats, poi_time, poi_dist):
        # === FIX 1: تبدیل ورودی‌های 1 بعدی به 2 بعدی برای PyG ===
        # PyG انتظار دارد همه ویژگی‌های نود (N, D) باشند.
        if poi_cats.dim() == 1:
            poi_cats = poi_cats.unsqueeze(-1)  # تبدیل (N) به (N, 1)
            
        x_trans = self.lin(x)
        
        return self.propagate(edge_index, 
                              x=x_trans, 
                              cats=poi_cats, 
                              time=poi_time, 
                              dist=poi_dist)

    def message(self, x_i, x_j, index,
                cats_i, cats_j, 
                time_i, time_j, 
                dist_i, dist_j):
        
        # --- A. GAT Standard ---
        gat_input = torch.cat([x_i, x_j], dim=-1) 
        alpha_gat = (gat_input * self.att_vec).sum(dim=-1)
        alpha_gat = F.leaky_relu(alpha_gat, 0.2)
        
        # --- B. Context-Adaptive ---
        
        # === FIX 2: هندل کردن ابعاد اضافی ===
        # چون cats_i الان (E, 1) است، باید squeeze شود تا Embedding درست کار کند
        cat_emb_i = self.cat_embed(cats_i.squeeze(-1))
        cat_emb_j = self.cat_embed(cats_j.squeeze(-1))
        
        alpha_cat = self.ada_att_cat(cat_emb_i, cat_emb_j).view(-1)
        alpha_time = self.ada_att_time(time_i, time_j).view(-1)
        alpha_dist = self.ada_att_dist(dist_i, dist_j).view(-1)
        
        # --- C. Combine ---
        b = F.softmax(self.betas, dim=0)
        context_term = -(b[0]*alpha_cat + b[1]*alpha_time + b[2]*alpha_dist)
        context_weight = torch.exp(context_term)
        
        # --- D. Final Weight ---
        final_alpha = alpha_gat * context_weight
        
        # تبدیل به (E, 1) برای Softmax
        final_alpha = final_alpha.view(-1, 1)
        final_alpha = softmax(final_alpha, index, dim=0)
        final_alpha = F.dropout(final_alpha, p=self.dropout, training=self.training)
        
        return x_j * final_alpha

    def update(self, aggr_out):
        return F.elu(aggr_out)