import os
import torch

class Config:
    def __init__(self, city='SIN'):
        self.CITY = city
        self.DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # مسیرها
        self.BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        self.DATA_RAW_DIR = os.path.join(self.BASE_DIR, 'data/raw')
        self.DATA_PROCESSED_DIR = os.path.join(self.BASE_DIR, 'data/processed')
        os.makedirs(self.DATA_PROCESSED_DIR, exist_ok=True)
        
        # مسیر فایل‌های کش (مخصوص هر شهر جداگانه)
        self.CACHE_DATA_PATH = os.path.join(self.DATA_PROCESSED_DIR, f'data_{city}.pkl')
        self.CACHE_GRAPH_PATH = os.path.join(self.DATA_PROCESSED_DIR, f'graph_{city}.pt')
        self.BEST_MODEL_PATH = os.path.join(self.BASE_DIR, f'best_model_{city}.pth')

        # هایپرپارامترهای مدل
        self.BATCH_SIZE = 512
        self.EPOCHS = 30
        self.LEARNING_RATE = 0.001
        self.EMBED_DIM = 128
        self.DROPOUT = 0.3
        self.WEIGHT_DECAY = 1e-4
        self.PATIENCE = 5
        self.MAX_SEQ_LEN = 20  # طول ثابت توالی‌ها
        
        # تنظیمات فیلترینگ داده
        self.MIN_POI_INTERACTIONS = 10
        self.MIN_USER_CHECKINS = 15
        self.MIN_TRAJ_LENGTH = 5

        # مختصات جغرافیایی شهرها (Bounding Boxes)
        self.CITY_BOXES = {
            'NYC': {'lat_min': 40.4774, 'lat_max': 40.9176, 'lon_min': -74.2591, 'lon_max': -73.7002},
            'TKY': {'lat_min': 35.5011, 'lat_max': 35.8986, 'lon_min': 138.9428, 'lon_max': 139.9213},
            'SIN': {'lat_min': 1.1500,  'lat_max': 1.4700,  'lon_min': 103.6000, 'lon_max': 104.0400}
        }

    def get_box(self):
        return self.CITY_BOXES[self.CITY]