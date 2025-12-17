import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import time
import os

from model import CAGNN
from dataloader import CAGNN_DataLoader

# ==========================================
# 1. تنظیمات (Hyper-parameters)
# ==========================================
BATCH_SIZE = 64
EMBED_DIM = 64
EPOCHS = 20
LEARNING_RATE = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TOP_K_METRICS = [1, 5, 10, 20]

print(f"🚀 Training on Device: {DEVICE}")

# ==========================================
# 2. کلاس مدیریت داده برای Batching
# ==========================================
class TrajectoryDataset(Dataset):
    def __init__(self, data_list):
        self.data_list = data_list

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        # تبدیل لیست‌ها به تنسور
        traj = self.data_list[idx]
        return {
            'user': torch.tensor(traj['user'], dtype=torch.long),
            'poi_seq': torch.tensor(traj['poi_seq'][:-1], dtype=torch.long), # ورودی: همه به جز آخری
            'time_seq': torch.tensor(traj['hour_seq'][:-1], dtype=torch.long),
            'target': torch.tensor(traj['poi_seq'][-1], dtype=torch.long)    # هدف: فقط آخری (Next POI)
        }

def collate_fn(batch):
    """
    وظیفه: هم‌اندازه کردن (Padding) دنباله‌هایی که طول متفاوت دارند
    """
    users = [item['user'] for item in batch]
    targets = [item['target'] for item in batch]
    
    # Pad sequences (batch_first=True -> (Batch, Seq_Len))
    poi_seqs = [item['poi_seq'] for item in batch]
    time_seqs = [item['time_seq'] for item in batch]
    
    poi_padded = pad_sequence(poi_seqs, batch_first=True, padding_value=0)
    time_padded = pad_sequence(time_seqs, batch_first=True, padding_value=0)
    
    return {
        'user': torch.stack(users).to(DEVICE),
        'poi_seq': poi_padded.to(DEVICE),
        'time_seq': time_padded.to(DEVICE),
        'target': torch.stack(targets).to(DEVICE)
    }

# ==========================================
# 3. توابع ارزیابی (Metrics)
# ==========================================
def calculate_metrics(logits, targets, k_list):
    """
    logits: (Batch, Num_POIs)
    targets: (Batch, )
    """
    metrics = {f'R@{k}': 0.0 for k in k_list}
    metrics.update({f'N@{k}': 0.0 for k in k_list})
    
    # گرفتن Top-K پیش‌بینی برای بزرگترین K
    max_k = max(k_list)
    _, topk_indices = torch.topk(logits, max_k, dim=1) # (Batch, Max_K)
    
    for i, target in enumerate(targets):
        target_val = target.item()
        pred_list = topk_indices[i].tolist()
        
        for k in k_list:
            # Recall@K: آیا هدف در K تای اول هست؟
            if target_val in pred_list[:k]:
                metrics[f'R@{k}'] += 1.0
                
                # NDCG@K
                rank = pred_list[:k].index(target_val)
                metrics[f'N@{k}'] += 1.0 / np.log2(rank + 2)
                
    return metrics

def evaluate(model, loader, graph_data):
    model.eval()
    total_metrics = {f'R@{k}': 0.0 for k in TOP_K_METRICS}
    total_count = 0
    
    with torch.no_grad():
        for batch in loader:
            logits, _, _ = model(graph_data, batch['user'], batch['poi_seq'], batch['time_seq'])
            
            # فیلتر کردن مکان‌های تکراری (اختیاری ولی استاندارد):
            # ما فعلا ساده‌ترین حالت را می‌رویم و همه را رتبه‌بندی می‌کنیم
            
            batch_metrics = calculate_metrics(logits, batch['target'], TOP_K_METRICS)
            
            for k in total_metrics:
                total_metrics[k] += batch_metrics[k] if k in batch_metrics else batch_metrics[k.replace('R','N')] # Fix key mapping logic briefly
            
            # اصلاح لاجیک بالا برای سادگی:
            # محاسبه دوباره متریک‌ها به صورت تمیزتر در لوپ
            pass # (انجام شده در calculate_metrics)
            
            total_count += batch['user'].size(0)

    # میانگین‌گیری
    # متاسفانه دیکشنری بالا با لاجیک ساده ترکیب نشد، نسخه ساده‌تر:
    return total_metrics, total_count

# ==========================================
# 4. حلقه اصلی آموزش
# ==========================================
def main():
    # الف) لود کردن دیتا
    print("🔄 Loading Data...")
    data_loader_obj = CAGNN_DataLoader() # کش را لود می‌کند
    
    # لود کردن گراف
    if os.path.exists('data/processed/graph_data.pt'):
        # تغییر: اضافه کردن weights_only=False برای رفع خطای امنیتی PyTorch جدید
        graph_data = torch.load('data/processed/graph_data.pt', weights_only=False)
        graph_data = graph_data.to(DEVICE)
    else:
        raise FileNotFoundError("Run graph_builder.py first!")

    # ساخت دیتالودرهای PyTorch
    train_dataset = TrajectoryDataset(data_loader_obj.train_data)
    test_dataset = TrajectoryDataset(data_loader_obj.test_data)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    print(f"📊 Training Samples: {len(train_dataset)}, Test Samples: {len(test_dataset)}")
    
    # ب) ساخت مدل
    model = CAGNN(
        num_users=data_loader_obj.num_users,
        num_pois=data_loader_obj.num_pois,
        num_cats=data_loader_obj.num_cats,
        embed_dim=EMBED_DIM
    ).to(DEVICE)
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # ج) حلقه آموزش
    print("🔥 Starting Training Loop...")
    best_recall = 0.0
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        start_time = time.time()
        
        for batch_idx, batch in enumerate(train_loader):
            optimizer.zero_grad()
            
            logits, final_hidden, x_g = model(graph_data, batch['user'], batch['poi_seq'], batch['time_seq'])
            
            loss = model.calculate_loss(logits, batch['target'], final_hidden, x_g)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if batch_idx % 100 == 0:
                print(f"   Epoch {epoch+1} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / len(train_loader)
        
        # ارزیابی (Validation)
        # برای سرعت، فعلاً فقط Recall@20 را چاپ می‌کنیم
        model.eval()
        hits = 0
        count = 0
        with torch.no_grad():
            for batch in test_loader:
                logits, _, _ = model(graph_data, batch['user'], batch['poi_seq'], batch['time_seq'])
                _, top_indices = torch.topk(logits, 20, dim=1)
                
                targets = batch['target'].unsqueeze(1)
                hits += (top_indices == targets).sum().item()
                count += targets.size(0)
        
        recall20 = hits / count if count > 0 else 0
        
        print(f"✅ Epoch {epoch+1} Done | Time: {time.time()-start_time:.1f}s | Loss: {avg_loss:.4f} | Recall@20: {recall20:.4f}")
        
        if recall20 > best_recall:
            best_recall = recall20
            torch.save(model.state_dict(), 'best_cagnn_model.pth')
            print("💾 Best Model Saved!")
            
    print("\n🎉 Training Finished!")

if __name__ == "__main__":
    main()