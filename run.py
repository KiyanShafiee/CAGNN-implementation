import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from tqdm import tqdm
import argparse

# ماژول‌های خودمان
from config import Config
from dataloader import CAGNN_DataLoader
from graph_builder import CAGNN_GraphBuilder
from model import CAGNN
from utils import POIDataset, calculate_metrics

def main():
    # دریافت شهر از خط فرمان (پیش‌فرض: NYC)
    parser = argparse.ArgumentParser()
    parser.add_argument('--city', type=str, default='SIN', choices=['NYC', 'TKY', 'SIN'], help='Target City')
    args = parser.parse_args()

    # 1. تنظیمات
    cfg = Config(city=args.city)
    print(f"🚀 Running CAGNN for {cfg.CITY} on {cfg.DEVICE}")

    # 2. لود دیتا و گراف
    loader = CAGNN_DataLoader(cfg)
    CAGNN_GraphBuilder(loader, cfg) # اگر نباشد می‌سازد
    
    print("🕸️ Loading Graph...")
    graph_data = torch.load(cfg.CACHE_GRAPH_PATH)
    edge_index = graph_data['edge_index'].to(cfg.DEVICE)
    edge_attr = graph_data['edge_attr'].to(cfg.DEVICE)
    poi_cats = graph_data['poi_cats'].to(cfg.DEVICE)

    # 3. دیتالودرها
    train_dl = DataLoader(POIDataset(loader.train_data, cfg.MAX_SEQ_LEN), batch_size=cfg.BATCH_SIZE, shuffle=True, pin_memory=True)
    val_dl = DataLoader(POIDataset(loader.val_data, cfg.MAX_SEQ_LEN), batch_size=cfg.BATCH_SIZE, shuffle=False, pin_memory=True)
    test_dl = DataLoader(POIDataset(loader.test_data, cfg.MAX_SEQ_LEN), batch_size=cfg.BATCH_SIZE, shuffle=False, pin_memory=True)

    # 4. مدل
    model = CAGNN(loader.num_pois, loader.num_cats, cfg).to(cfg.DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    scaler = GradScaler('cuda')

    # 5. آموزش
    best_ndcg = 0
    patience = 0
    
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
                out = model(p_seq, h_seq, poi_cats, edge_index, edge_attr)
                loss = criterion(out, targets)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
            loop.set_postfix({'loss': f"{loss.item():.4f}"})
            
        # ارزیابی
        model.eval()
        hits, ndcg, count = 0, 0, 0
        with torch.no_grad():
            for batch in val_dl:
                p_seq = batch['poi_seq'].to(cfg.DEVICE)
                h_seq = batch['hour_seq'].to(cfg.DEVICE)
                targets = batch['target'].to(cfg.DEVICE)
                with autocast('cuda'):
                    out = model(p_seq, h_seq, poi_cats, edge_index, edge_attr)
                h, n = calculate_metrics(out, targets)
                hits += h; ndcg += n; count += len(targets)
        
        val_hr, val_ndcg = hits/count, ndcg/count
        print(f"✅ Ep {epoch+1} ({cfg.CITY}): Loss={total_loss/len(train_dl):.4f} | HR={val_hr:.4f} | NDCG={val_ndcg:.4f}")
        
        if val_ndcg > best_ndcg:
            best_ndcg = val_ndcg
            torch.save(model.state_dict(), cfg.BEST_MODEL_PATH)
            patience = 0
            print("   🏆 Saved Best Model")
        else:
            patience += 1
            if patience >= cfg.PATIENCE:
                print("🛑 Early Stopping"); break

    # 6. تست نهایی
    model.load_state_dict(torch.load(cfg.BEST_MODEL_PATH))
    model.eval()
    hits, ndcg, count = 0, 0, 0
    with torch.no_grad():
        for batch in test_dl:
            p_seq = batch['poi_seq'].to(cfg.DEVICE)
            h_seq = batch['hour_seq'].to(cfg.DEVICE)
            targets = batch['target'].to(cfg.DEVICE)
            with autocast('cuda'):
                out = model(p_seq, h_seq, poi_cats, edge_index, edge_attr)
            h, n = calculate_metrics(out, targets)
            hits += h; ndcg += n; count += len(targets)
            
    print(f"\n🎉 {cfg.CITY} Final Results: HR@10={hits/count:.4f} | NDCG@10={ndcg/count:.4f}")

if __name__ == "__main__":
    main()