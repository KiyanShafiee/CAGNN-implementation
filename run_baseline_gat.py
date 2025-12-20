import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from tqdm import tqdm
import argparse
import os

# استفاده از ماژول‌های موجود برای جلوگیری از دوباره‌کاری
from config import Config
from dataloader import CAGNN_DataLoader
from utils import POIDataset, calculate_metrics

# تلاش برای ایمپورت GAT استاندارد
try:
    from torch_geometric.nn import GATConv
except ImportError:
    print("❌ Error: torch_geometric not installed.")
    exit()

# ==========================================
# 1. تعریف مدل پایه (Standard GAT + Transformer)
# ==========================================
class BaselineGAT(nn.Module):
    def __init__(self, num_pois, num_cats, config):
        super(BaselineGAT, self).__init__()
        dim = config.EMBED_DIM
        
        # امبدینگ‌ها
        self.poi_emb = nn.Embedding(num_pois, dim, padding_idx=0)
        self.cat_emb = nn.Embedding(num_cats, dim, padding_idx=0)
        self.hour_emb = nn.Embedding(24, dim)
        self.pos_enc = nn.Parameter(torch.randn(1, 100, dim))
        
        # --- تفاوت اصلی با CAGNN ---
        # اینجا از GATConv استاندارد استفاده می‌کنیم
        # و دیگر خبری از Context-Adaptive Attention و توزیع‌ها نیست
        self.gnn1 = GATConv(dim, dim, heads=2, concat=False, dropout=config.DROPOUT)
        self.gnn2 = GATConv(dim, dim, heads=1, concat=False, dropout=config.DROPOUT)
        
        # Transformer (Sequential Part)
        enc_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=4, dim_feedforward=512, 
                                               dropout=config.DROPOUT, batch_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        
        # Fusion Gate
        self.gate = nn.Linear(dim * 2, dim)
        self.fc_out = nn.Linear(dim, num_pois)
        self.dropout = nn.Dropout(config.DROPOUT)

    def forward(self, poi_seq, hour_seq, poi_cats, edge_index):
        # 1. بخش گراف (Standard GAT)
        # فقط مکان و کتگوری را استفاده می‌کند (بدون فاصله و زمان لبه‌ها)
        x = self.poi_emb.weight + self.cat_emb(poi_cats)
        
        # عبور از گراف
        gnn_out = F.elu(self.gnn1(x, edge_index))
        gnn_out = self.gnn2(gnn_out, edge_index)
        
        batch_graph = gnn_out[poi_seq] # [Batch, SeqLen, Dim]
        
        # 2. بخش توالی (Transformer)
        batch_cats = poi_cats[poi_seq]
        seq_emb = self.poi_emb(poi_seq) + self.cat_emb(batch_cats) + self.hour_emb(hour_seq)
        seq_emb += self.pos_enc[:, :poi_seq.size(1), :]
        
        padding_mask = (poi_seq == 0)
        batch_seq = self.transformer(seq_emb, src_key_padding_mask=padding_mask)
        
        # 3. ترکیب (Simple Gating instead of Mutual Loss)
        # در مدل‌های بیس‌لاین معمولاً از گیت ساده استفاده می‌شود
        concat = torch.cat([batch_seq, batch_graph], dim=-1)
        gate_weight = torch.sigmoid(self.gate(concat))
        final = gate_weight * batch_seq + (1 - gate_weight) * batch_graph
        
        # پیش‌بینی
        last_item = final[:, -1, :]
        return self.fc_out(self.dropout(last_item))

# ==========================================
# 2. بدنه اصلی اجرا (Training Loop)
# ==========================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--city', type=str, default='SIN', help='City: NYC, TKY, SIN')
    args = parser.parse_args()

    # تنظیمات (از همان فایل Config پروژه استفاده می‌کنیم)
    cfg = Config(city=args.city)
    print(f"🚀 Running BASELINE (Standard GAT) for {cfg.CITY}")
    
    # لود داده‌ها
    loader = CAGNN_DataLoader(cfg)
    
    # لود گراف (فقط ساختار گراف مهم است، ویژگی یال‌ها استفاده نمی‌شود)
    if not os.path.exists(cfg.CACHE_GRAPH_PATH):
        print("❌ Graph not found! Run the main model first to generate graph.")
        return
        
    graph_data = torch.load(cfg.CACHE_GRAPH_PATH)
    edge_index = graph_data['edge_index'].to(cfg.DEVICE)
    poi_cats = graph_data['poi_cats'].to(cfg.DEVICE)

    # دیتالودرها
    train_dl = DataLoader(POIDataset(loader.train_data, cfg.MAX_SEQ_LEN), 
                          batch_size=cfg.BATCH_SIZE, shuffle=True, pin_memory=True)
    val_dl = DataLoader(POIDataset(loader.val_data, cfg.MAX_SEQ_LEN), 
                        batch_size=cfg.BATCH_SIZE, shuffle=False, pin_memory=True)
    test_dl = DataLoader(POIDataset(loader.test_data, cfg.MAX_SEQ_LEN), 
                         batch_size=cfg.BATCH_SIZE, shuffle=False, pin_memory=True)

    # مدل و بهینه‌ساز
    model = BaselineGAT(loader.num_pois, loader.num_cats, cfg).to(cfg.DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    scaler = GradScaler('cuda')

    best_ndcg = 0
    patience = 0
    model_save_path = os.path.join(cfg.BASE_DIR, f'baseline_gat_{cfg.CITY}.pth')

    print("▶️ Starting Training...")
    
    for epoch in range(cfg.EPOCHS):
        model.train()
        total_loss = 0
        loop = tqdm(train_dl, desc=f"Ep {epoch+1}/{cfg.EPOCHS}", leave=False)
        
        for batch in loop:
            p_seq = batch['poi_seq'].to(cfg.DEVICE)
            h_seq = batch['hour_seq'].to(cfg.DEVICE)
            targets = batch['target'].to(cfg.DEVICE)
            
            optimizer.zero_grad()
            with autocast('cuda'):
                # ورودی‌ها ساده‌تر هستند (بدون توزیع‌ها)
                logits = model(p_seq, h_seq, poi_cats, edge_index)
                loss = criterion(logits, targets)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item()
            loop.set_postfix({'loss': f"{loss.item():.2f}"})
            
        # ارزیابی
        model.eval()
        hits, ndcg, count = 0, 0, 0
        with torch.no_grad():
            for batch in val_dl:
                p_seq = batch['poi_seq'].to(cfg.DEVICE)
                h_seq = batch['hour_seq'].to(cfg.DEVICE)
                targets = batch['target'].to(cfg.DEVICE)
                with autocast('cuda'):
                    logits = model(p_seq, h_seq, poi_cats, edge_index)
                h, n = calculate_metrics(logits, targets)
                hits += h; ndcg += n; count += len(targets)
        
        val_hr, val_ndcg = hits/count, ndcg/count
        print(f"✅ Ep {epoch+1}: Loss={total_loss/len(train_dl):.4f} | HR={val_hr:.4f} | NDCG={val_ndcg:.4f}")
        
        if val_ndcg > best_ndcg:
            best_ndcg = val_ndcg
            torch.save(model.state_dict(), model_save_path)
            patience = 0
            print("   🏆 Saved Best Baseline")
        else:
            patience += 1
            if patience >= cfg.PATIENCE:
                print("🛑 Early Stopping"); break

    # تست نهایی
    print("\n🧪 Final Test on Baseline...")
    model.load_state_dict(torch.load(model_save_path))
    model.eval()
    hits_5, ndcg_5, hits_10, ndcg_10, count = 0, 0, 0, 0, 0
    
    with torch.no_grad():
        for batch in test_dl:
            p_seq = batch['poi_seq'].to(cfg.DEVICE)
            h_seq = batch['hour_seq'].to(cfg.DEVICE)
            targets = batch['target'].to(cfg.DEVICE)
            with autocast('cuda'):
                logits = model(p_seq, h_seq, poi_cats, edge_index)
            
            h5, n5 = calculate_metrics(logits, targets, k=5)
            h10, n10 = calculate_metrics(logits, targets, k=10)
            hits_5 += h5; ndcg_5 += n5; hits_10 += h10; ndcg_10 += n10; count += len(targets)
            
    print(f"\n📉 Baseline Results for {cfg.CITY}:")
    print(f"   HR@5: {hits_5/count:.4f} | NDCG@5: {ndcg_5/count:.4f}")
    print(f"   HR@10: {hits_10/count:.4f} | NDCG@10: {ndcg_10/count:.4f}")

if __name__ == "__main__":
    main()