import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from tqdm import tqdm
import argparse
import numpy as np
import os

# ماژول‌های پروژه
from config import Config
from dataloader import CAGNN_DataLoader
from graph_builder import CAGNN_GraphBuilder
from model import CAGNN
from utils import POIDataset, calculate_metrics

# --- تابع محاسبه لاس Mutual (نسخه اصلاح شده Log-Space) ---
def calc_mutual_loss(h_seq, h_graph, mask):
    active_elements = mask.sum() 
    if active_elements == 0: return torch.tensor(0.0, device=h_seq.device)

    # 1. تبدیل به Log-Space (برای هر دو)
    log_p_seq = F.log_softmax(h_seq, dim=-1)
    log_p_graph = F.log_softmax(h_graph, dim=-1)
    
    # 2. محاسبه KL Divergence
    # J_sg: KL(Seq || Graph) -> Input: Graph(Log), Target: Seq(Log)
    kl_sg = F.kl_div(log_p_graph, log_p_seq, reduction='none', log_target=True)
    loss_sg = (kl_sg.sum(dim=-1) * mask).sum() / active_elements
    
    # J_gs: KL(Graph || Seq) -> Input: Seq(Log), Target: Graph(Log)
    kl_gs = F.kl_div(log_p_seq, log_p_graph, reduction='none', log_target=True)
    loss_gs = (kl_gs.sum(dim=-1) * mask).sum() / active_elements
    
    return loss_sg + loss_gs

# --- تابع ارزیابی (آپدیت شده با ورودی‌های جدید) ---
def evaluate(model, val_dl, cfg, edge_index, poi_cats, poi_time_dist, poi_dist_src, poi_dist_dst):
    model.eval()
    hits, ndcg, count = 0, 0, 0
    with torch.no_grad():
        for batch in val_dl:
            p_seq = batch['poi_seq'].to(cfg.DEVICE)
            h_seq = batch['hour_seq'].to(cfg.DEVICE)
            u_idx = batch['user'].to(cfg.DEVICE) # <--- ورودی جدید: کاربر
            targets = batch['target'].to(cfg.DEVICE)
            
            with autocast('cuda'):
                # فراخوانی با آرگومان‌های کامل
                logits, _, _ = model(p_seq, h_seq, u_idx, poi_cats, edge_index, 
                                     poi_time_dist, poi_dist_src, poi_dist_dst)
            
            h, n = calculate_metrics(logits, targets)
            hits += h; ndcg += n; count += len(targets)
    return hits/count, ndcg/count

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--city', type=str, default='SIN', help='City: NYC, TKY, SIN')
    parser.add_argument('--beta', type=float, default=1.0, help='Weight for Mutual Loss')
    parser.add_argument('--resume', action='store_true', help='Resume training from best model') 
    args = parser.parse_args()

    # 1. تنظیمات
    cfg = Config(city=args.city)
    print(f"🚀 Running CAGNN for {cfg.CITY} | Device: {cfg.DEVICE}")

    # 2. لود داده‌ها
    loader = CAGNN_DataLoader(cfg)
    CAGNN_GraphBuilder(loader, cfg)
    
    # لود گراف
    graph_data = torch.load(cfg.CACHE_GRAPH_PATH)
    edge_index = graph_data['edge_index'].to(cfg.DEVICE)
    poi_cats = graph_data['poi_cats'].to(cfg.DEVICE)
    
    # لود توزیع‌های Context (شامل توزیع‌های دوگانه مکانی)
    poi_time_dist = torch.tensor(loader.poi_time_dist, dtype=torch.float).to(cfg.DEVICE)
    poi_dist_src = torch.tensor(loader.poi_dist_src, dtype=torch.float).to(cfg.DEVICE) # <--- جدید
    poi_dist_dst = torch.tensor(loader.poi_dist_dst, dtype=torch.float).to(cfg.DEVICE) # <--- جدید

    # 3. دیتالودرها
    train_dl = DataLoader(POIDataset(loader.train_data, cfg.MAX_SEQ_LEN), batch_size=cfg.BATCH_SIZE, shuffle=True, pin_memory=True)
    val_dl = DataLoader(POIDataset(loader.val_data, cfg.MAX_SEQ_LEN), batch_size=cfg.BATCH_SIZE, shuffle=False, pin_memory=True)
    test_dl = DataLoader(POIDataset(loader.test_data, cfg.MAX_SEQ_LEN), batch_size=cfg.BATCH_SIZE, shuffle=False, pin_memory=True)

    # 4. مدل (اضافه شدن num_users)
    model = CAGNN(loader.num_pois, loader.num_cats, loader.num_users, cfg).to(cfg.DEVICE)
    
    optimizer = optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    criterion_pred = nn.CrossEntropyLoss(ignore_index=0)
    scaler = GradScaler('cuda')

    best_ndcg = 0
    
    # منطق Resume
    if args.resume:
        if os.path.exists(cfg.BEST_MODEL_PATH):
            print(f"📥 Loading checkpoint from {cfg.BEST_MODEL_PATH}...")
            model.load_state_dict(torch.load(cfg.BEST_MODEL_PATH))
            print("📊 Calculating current metrics...")
            val_hr, val_ndcg = evaluate(model, val_dl, cfg, edge_index, poi_cats, 
                                        poi_time_dist, poi_dist_src, poi_dist_dst)
            best_ndcg = val_ndcg
            print(f"🔄 Resuming with Best NDCG: {best_ndcg:.4f}")
        else:
            print("⚠️ Checkpoint not found! Starting from scratch.")

    # 5. آموزش
    patience = 0
    print(f"▶️ Starting Training for {cfg.EPOCHS} epochs...")
    
    for epoch in range(cfg.EPOCHS):
        model.train()
        epoch_loss = 0
        loop = tqdm(train_dl, desc=f"Ep {epoch+1}/{cfg.EPOCHS}", leave=False)
        
        for batch in loop:
            p_seq = batch['poi_seq'].to(cfg.DEVICE)
            h_seq = batch['hour_seq'].to(cfg.DEVICE)
            u_idx = batch['user'].to(cfg.DEVICE) # <--- دریافت کاربر
            targets = batch['target'].to(cfg.DEVICE)
            
            optimizer.zero_grad()
            with autocast('cuda'):
                # فراخوانی مدل با تمام پارامترهای جدید
                logits, h_seq_out, h_graph_out = model(
                    p_seq, h_seq, u_idx, poi_cats, edge_index, 
                    poi_time_dist, poi_dist_src, poi_dist_dst
                )
                
                loss_l = criterion_pred(logits, targets)
                mask = (p_seq != 0).float()
                loss_m = calc_mutual_loss(h_seq_out, h_graph_out, mask)
                loss = loss_l + args.beta * loss_m
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            epoch_loss += loss.item()
            loop.set_postfix({'loss': f"{loss.item():.2f}"})
            
        # ارزیابی
        val_hr, val_ndcg = evaluate(model, val_dl, cfg, edge_index, poi_cats, 
                                    poi_time_dist, poi_dist_src, poi_dist_dst)
        
        print(f"✅ Ep {epoch+1}: Loss={epoch_loss/len(train_dl):.4f} | HR={val_hr:.4f} | NDCG={val_ndcg:.4f}")
        
        if val_ndcg > best_ndcg:
            best_ndcg = val_ndcg
            torch.save(model.state_dict(), cfg.BEST_MODEL_PATH)
            patience = 0
            print("   🏆 Saved New Best Model")
        else:
            patience += 1
            if patience >= cfg.PATIENCE:
                print("🛑 Early Stopping"); break

    # 6. تست نهایی
    print("\n🧪 Final Test on Best Model...")
    model.load_state_dict(torch.load(cfg.BEST_MODEL_PATH))
    model.eval()
    hits_5, ndcg_5, hits_10, ndcg_10, count = 0, 0, 0, 0, 0
    
    with torch.no_grad():
        for batch in test_dl:
            p_seq = batch['poi_seq'].to(cfg.DEVICE)
            h_seq = batch['hour_seq'].to(cfg.DEVICE)
            u_idx = batch['user'].to(cfg.DEVICE)
            targets = batch['target'].to(cfg.DEVICE)
            
            with autocast('cuda'):
                logits, _, _ = model(p_seq, h_seq, u_idx, poi_cats, edge_index, 
                                     poi_time_dist, poi_dist_src, poi_dist_dst)
            
            h5, n5 = calculate_metrics(logits, targets, k=5)
            h10, n10 = calculate_metrics(logits, targets, k=10)
            hits_5 += h5; ndcg_5 += n5; hits_10 += h10; ndcg_10 += n10; count += len(targets)
            
    print(f"\n🎉 Results for {cfg.CITY}:")
    print(f"   HR@5: {hits_5/count:.4f} | NDCG@5: {ndcg_5/count:.4f}")
    print(f"   HR@10: {hits_10/count:.4f} | NDCG@10: {ndcg_10/count:.4f}")

if __name__ == "__main__":
    main()