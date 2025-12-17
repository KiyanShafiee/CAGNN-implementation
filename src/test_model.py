import torch
from model import CAGNN
from torch_geometric.data import Data

def test_full_model():
    print("🚀 Testing Full CAGNN Model Architecture...")
    
    # --- 1. تنظیمات ---
    num_users = 50
    num_pois = 100
    num_cats = 10
    embed_dim = 32
    batch_size = 4
    seq_len = 5
    
    # --- 2. ساخت داده گراف مصنوعی (Global) ---
    edge_index = torch.randint(0, num_pois, (2, 300)) # 300 یال تصادفی
    x = torch.arange(num_pois) # ویژگی نودها (آیدی)
    
    # ویژگی‌های Contextual برای گراف
    poi_cats = torch.randint(0, num_cats, (num_pois,))
    poi_time = torch.randn(num_pois, 24)
    poi_dist = torch.randn(num_pois, 10)
    
    graph_data = Data(x=x, edge_index=edge_index, 
                      poi_cats=poi_cats, poi_time=poi_time, poi_dist=poi_dist)
    
    # --- 3. ساخت داده ورودی کاربر (Batch) ---
    user_seq = torch.randint(0, num_users, (batch_size,))
    poi_seq = torch.randint(0, num_pois, (batch_size, seq_len)) # تاریخچه بازدید
    time_seq = torch.randint(0, 24, (batch_size, seq_len))      # زمان بازدید
    
    target_poi = torch.randint(0, num_pois, (batch_size,))      # برچسب واقعی (Next POI)
    
    # --- 4. ساخت مدل ---
    model = CAGNN(num_users, num_pois, num_cats, embed_dim=embed_dim)
    
    # --- 5. اجرا (Forward Pass) ---
    print("   -> Running Forward Pass...")
    logits, final_hidden, x_g = model(graph_data, user_seq, poi_seq, time_seq)
    
    print(f"      Logits Shape: {logits.shape} (Expected: [{batch_size}, {num_pois}])")
    assert logits.shape == (batch_size, num_pois)
    
    # --- 6. محاسبه خطا (Loss) ---
    print("   -> Calculating Loss...")
    loss = model.calculate_loss(logits, target_poi, final_hidden, x_g)
    
    print(f"      Loss Value: {loss.item()}")
    
    # --- 7. انتشار به عقب (Backward) ---
    print("   -> Running Backward Pass (Gradient Check)...")
    loss.backward()
    print("✅ Model Test Passed Successfully!")

if __name__ == "__main__":
    test_full_model()