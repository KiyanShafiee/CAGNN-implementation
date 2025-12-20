import torch
from torch.utils.data import Dataset

class POIDataset(Dataset):
    def __init__(self, data_list, max_len=20):
        self.data = data_list
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        
        # استخراج داده‌ها
        p_seq = item['poi_seq']
        h_seq = item['hour_seq']
        target = item['target']
        
        # <--- نکته مهم: اگر کش قدیمی باشد، ممکن است 'user' نباشد.
        # اما چون شما کش را تازه ساختید، این کلید وجود دارد.
        user = item['user'] 
        
        # تنسورهای خالی (صفر) برای پدینگ
        padded_poi = torch.zeros(self.max_len, dtype=torch.long)
        padded_hour = torch.zeros(self.max_len, dtype=torch.long)
        
        seq_len = len(p_seq)
        if seq_len > 0:
            # برش اگر طولانی‌تر از حد مجاز باشد
            if seq_len > self.max_len:
                p_seq = p_seq[-self.max_len:]
                h_seq = h_seq[-self.max_len:]
                seq_len = self.max_len
                
            # Left Padding: داده‌ها در انتهای آرایه قرار می‌گیرند
            padded_poi[-seq_len:] = torch.tensor(p_seq, dtype=torch.long)
            padded_hour[-seq_len:] = torch.tensor(h_seq, dtype=torch.long)
            
        return {
            'poi_seq': padded_poi,
            'hour_seq': padded_hour,
            'user': torch.tensor(user, dtype=torch.long), # <--- این خط حیاتی است
            'target': torch.tensor(target, dtype=torch.long)
        }

def calculate_metrics(logits, targets, k=10):
    """
    محاسبه HR@K و NDCG@K
    """
    _, topk = torch.topk(logits, k, dim=-1)
    targets = targets.unsqueeze(1)
    
    # Hit Ratio
    hits = (topk == targets).any(dim=1).float().sum().item()
    
    # NDCG
    rank = (topk == targets).nonzero()
    ndcg = 0
    if rank.numel() > 0:
        # rank[:, 1] gives the index (0 to k-1). Position is index + 1
        # Formula: 1 / log2(position + 1) -> 1 / log2(rank + 2)
        ndcg = (1.0 / torch.log2(rank[:, 1].float() + 2)).sum().item()
        
    return hits, ndcg