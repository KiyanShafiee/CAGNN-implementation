import torch
import torch.nn as nn
import torch.nn.functional as F
from layers import ContextAdaptiveGAT
import math

class PositionalEncoding(nn.Module):
    """
    Standard Positional Encoding for Transformer
    """
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]

class CAGNN(nn.Module):
    def __init__(self, num_users, num_pois, num_cats, 
                 embed_dim=64, gnn_layers=2, transformer_layers=2, 
                 n_heads=2, dropout=0.1):
        super(CAGNN, self).__init__()
        
        self.num_pois = num_pois
        self.embed_dim = embed_dim
        
        # --- 1. Embeddings ---
        self.poi_emb = nn.Embedding(num_pois, embed_dim)
        self.user_emb = nn.Embedding(num_users, embed_dim)
        self.time_emb = nn.Embedding(24, embed_dim) # 24 hours
        self.cat_emb = nn.Embedding(num_cats, embed_dim) # Used inside GAT
        
        # --- 2. Graph Module (Global Context) ---
        self.gnn_layers = nn.ModuleList()
        for _ in range(gnn_layers):
            self.gnn_layers.append(
                ContextAdaptiveGAT(embed_dim, embed_dim, 
                                   num_cats=num_cats, 
                                   dropout=dropout)
            )
            
        # --- 3. Sequential Module (Local Context) ---
        self.pos_encoder = PositionalEncoding(embed_dim)
        encoder_layers = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=n_heads, dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=transformer_layers)
        
        # --- 4. Final Prediction Head ---
        self.linear_final = nn.Linear(embed_dim, num_pois)
        self.dropout = nn.Dropout(dropout)
        
        self.init_weights()

    def init_weights(self):
        initrange = 0.1
        self.poi_emb.weight.data.uniform_(-initrange, initrange)
        self.user_emb.weight.data.uniform_(-initrange, initrange)
        self.linear_final.bias.data.zero_()
        self.linear_final.weight.data.uniform_(-initrange, initrange)

    def forward(self, graph_data, user_seq, poi_seq, time_seq):
        """
        graph_data: دیتای کل گراف (PyG Data object)
        user_seq: (Batch, ) آیدی کاربران
        poi_seq: (Batch, Seq_Len) دنباله مکان‌های بازدید شده
        time_seq: (Batch, Seq_Len) دنباله زمان‌های بازدید
        """
        
        # ==========================================
        # Phase 1: Global Context Learning (GNN)
        # ==========================================
        # امبدینگ اولیه نودهای گراف
        x_g = self.poi_emb(graph_data.x) 
        
        # اجرای لایه‌های GAT روی کل گراف
        for gnn in self.gnn_layers:
            x_g = gnn(x_g, 
                      graph_data.edge_index, 
                      graph_data.poi_cats, 
                      graph_data.poi_time, 
                      graph_data.poi_dist)
            
        # x_g الان شامل امبدینگ‌های غنی شده‌ی تمام POIهاست (Global View)
        
        # ==========================================
        # Phase 2: Sequential Learning (Transformer)
        # ==========================================
        # استخراج امبدینگ‌ها برای دنباله ورودی
        # poi_seq shape: (Batch, Seq_Len)
        
        # الف) استفاده از امبدینگ‌های خروجی گراف برای دنباله فعلی
        # ما آیدی‌های داخل poi_seq را از x_g (کل گراف) بیرون می‌کشیم
        # F.embedding می‌تواند از یک ماتریس (x_g) به عنوان دیکشنری استفاده کند
        seq_poi_emb = F.embedding(poi_seq, x_g) # (Batch, Seq_Len, Dim)
        
        # ب) اضافه کردن اطلاعات کاربر و زمان
        u_emb = self.user_emb(user_seq).unsqueeze(1) # (Batch, 1, Dim)
        t_emb = self.time_emb(time_seq) # (Batch, Seq_Len, Dim)
        
        # ترکیب ورودی‌ها (طبق فرمول 13: جمع یا الحاق. اینجا جمع استاندارد)
        # برودکست کردن یوزر روی کل طول دنباله
        seq_input = seq_poi_emb + u_emb + t_emb
        
        # ج) آماده‌سازی برای ترنسفورمر
        # ترنسفورمر پای‌تورچ ورودی (Seq_Len, Batch, Dim) می‌خواهد
        seq_input = seq_input.permute(1, 0, 2) 
        seq_input = self.pos_encoder(seq_input)
        
        # د) ایجاد ماسک (برای اینکه مدل آینده را نبیند - Causal Mask)
        sz = seq_input.size(0)
        mask = torch.triu(torch.ones(sz, sz) * float('-inf'), diagonal=1).to(seq_input.device)
        
        # اجرای ترنسفورمر
        seq_output = self.transformer_encoder(seq_input, mask=mask)
        
        # برگرداندن به (Batch, Seq_Len, Dim)
        seq_output = seq_output.permute(1, 0, 2)
        
        # ما فقط آخرین گام زمانی (پیش‌بینی بعدی) را می‌خواهیم
        final_hidden = seq_output[:, -1, :] # (Batch, Dim)
        
        # ==========================================
        # Phase 3: Prediction
        # ==========================================
        logits = self.linear_final(final_hidden) # (Batch, Num_POIs)
        
        return logits, final_hidden, x_g
    
    def calculate_loss(self, logits, targets, final_hidden, x_g, lambda_kl=0.1):
        """
        logits: خروجی مدل (Batch, Num_POIs)
        targets: واقعیت (Batch, ) - POI بعدی
        final_hidden: خروجی ترنسفورمر (Batch, Dim) - دیدگاه متوالی
        x_g: خروجی گراف (Num_Global_POIs, Dim) - دیدگاه گراف
        """
        # 1. Prediction Loss (Cross Entropy)
        loss_pred = F.cross_entropy(logits, targets)
        
        # 2. Mutual Enhancement Loss (KL Divergence) - Optional/Advanced
        # ایده: دیدگاه متوالی (User Preference) باید به دیدگاه گراف نزدیک باشد و بالعکس
        # برای سادگی فعلا فقط L2 Regularization یا Contrastive ساده
        # در مقاله فرمول 17 پیچیده است.
        # اینجا یک نسخه ساده‌شده پیاده می‌کنیم:
        # امبدینگ گرافِ تارگت واقعی باید به امبدینگ سیکوئنشال نزدیک باشد
        
        target_graph_emb = F.embedding(targets, x_g) # (Batch, Dim)
        
        # استفاده از Cosine Embedding Loss به عنوان تقریب ساده شده
        # ما می‌خواهیم final_hidden و target_graph_emb هم‌جهت باشند (Label 1)
        loss_mutual = F.cosine_embedding_loss(
            final_hidden, 
            target_graph_emb, 
            torch.ones(final_hidden.size(0)).to(final_hidden.device)
        )
        
        total_loss = loss_pred + lambda_kl * loss_mutual
        return total_loss