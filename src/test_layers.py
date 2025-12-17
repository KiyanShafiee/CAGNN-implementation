import torch
from layers import ContextAdaptiveGAT

def test_gat_layer():
    print("🧪 Testing ContextAdaptiveGAT Layer...")
    
    # تنظیمات فرضی
    num_nodes = 10
    in_dim = 32
    out_dim = 64
    num_cats = 5
    
    # ساخت داده مصنوعی (Dummy Data)
    x = torch.randn(num_nodes, in_dim) # ویژگی نودها
    
    # گراف: یال از 0->1, 1->2, ...
    edge_index = torch.tensor([
        [0, 1, 1, 2, 2, 3], # مبدا
        [1, 0, 2, 1, 3, 2]  # مقصد
    ], dtype=torch.long)
    
    # ویژگی‌های Contextual مصنوعی
    cats = torch.randint(0, num_cats, (num_nodes,))
    time = torch.randn(num_nodes, 24) # توزیع زمانی
    dist = torch.randn(num_nodes, 10) # توزیع مکانی
    
    # ساخت لایه
    model = ContextAdaptiveGAT(in_dim, out_dim, num_cats=num_cats)
    
    # ا
    out = model(x, edge_index, cats, time, dist)
    print("✅ Forward pass successful!")
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {out.shape}")
        
    assert out.shape == (num_nodes, out_dim), "❌ Shape mismatch!"
    print("✅ Output shape is correct.")
        
if __name__ == "__main__":
    test_gat_layer()