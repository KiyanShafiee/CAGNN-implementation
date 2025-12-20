import os
import torch

class Config:
    def __init__(self, city='SIN'):
        self.CITY = city
        self.DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        self.DATA_RAW_DIR = os.path.join(self.BASE_DIR, 'data/raw')
        self.DATA_PROCESSED_DIR = os.path.join(self.BASE_DIR, 'data/processed')
        os.makedirs(self.DATA_PROCESSED_DIR, exist_ok=True)
        
        self.CACHE_DATA_PATH = os.path.join(self.DATA_PROCESSED_DIR, f'data_{city}.pkl')
        self.CACHE_GRAPH_PATH = os.path.join(self.DATA_PROCESSED_DIR, f'graph_{city}.pt')
        self.BEST_MODEL_PATH = os.path.join(self.BASE_DIR, f'best_model_{city}.pth')

        # --- تنظیمات دقیق طبق مقاله (صفحه 8) ---
        
        if city == 'SIN':
            self.EMBED_DIM = 128     # مقاله: 150 
            self.LEARNING_RATE = 0.0001   # مقاله: 5e-5 (خیلی مهم!) 
            self.GNN_LAYERS = 3        # مقاله: 2 [cite: 386]
            self.TRANS_LAYERS = 2       # مقاله: 2 [cite: 386]
            self.MUTUAL_BETA = 1.0      # مقاله: 1.0 
            
        elif city == 'NY':
            self.EMBED_DIM = 150
            self.LEARNING_RATE = 1e-4
            self.GNN_LAYERS = 5
            self.TRANS_LAYERS = 2
            self.MUTUAL_BETA = 1.0

        elif city == 'PHO':
            self.EMBED_DIM = 180
            self.LEARNING_RATE = 1e-4
            self.GNN_LAYERS = 3
            self.TRANS_LAYERS = 5
            self.MUTUAL_BETA = 0.7
            
        else: # پیش‌فرض
            self.EMBED_DIM = 128
            self.LEARNING_RATE = 1e-3
            self.GNN_LAYERS = 2
            self.TRANS_LAYERS = 2
            self.MUTUAL_BETA = 1.0

        # سایر تنظیمات ثابت
        self.BATCH_SIZE = 512 # اگر مموری ارور داد کم کنید
        self.EPOCHS = 10     # تعداد ایپاک را بالا ببرید چون LR کم شده
        self.DROPOUT = 0.3    # مقاله: 0.3 [cite: 386] (برای SIN گفته نشده ولی معمولا همین است)
        self.WEIGHT_DECAY = 1e-4 # همان L2 Regularization (Eq. 22)
        self.PATIENCE = 10    # صبر بیشتر برای LR پایین
        
        self.MAX_SEQ_LEN = 20
        self.MIN_POI_INTERACTIONS = 10
        self.MIN_USER_CHECKINS = 15
        self.MIN_TRAJ_LENGTH = 5

        self.CITY_BOXES = {
            'NYC': {'lat_min': 40.4774, 'lat_max': 40.9176, 'lon_min': -74.2591, 'lon_max': -73.7002},
            'TKY': {'lat_min': 35.5011, 'lat_max': 35.8986, 'lon_min': 138.9428, 'lon_max': 139.9213},
            'SIN': {'lat_min': 1.1500,  'lat_max': 1.4700,  'lon_min': 103.6000, 'lon_max': 104.0400}
        }

    def get_box(self):
        return self.CITY_BOXES[self.CITY]