import os
import glob
import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
# ---------------------------------------------------------
# [新增] 引入进度条库
from tqdm import tqdm 
import time
# ---------------------------------------------------------

# ==========================================
# 1. 配置参数 (Configuration)
# ==========================================
DATA_ROOT = r"D:\Code" 
SAMPLE_RATE = 22050  
DURATION = 5         
N_MELS = 64          
BATCH_SIZE = 16      
EPOCHS = 10          
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

# ==========================================
# 2. 定义数据集类 (Dataset - 保持不变)
# ==========================================
class BirdAudioDataset(Dataset):
    def __init__(self, root_dir, target_sample_rate, duration, n_mels):
        self.files = []
        self.labels = []
        self.label_map = {} 
        
        classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        
        # 这里也可以加一个简单的进度条，扫描文件通常很快，但也可能因为文件多而慢
        print(f"Scanning {len(classes)} classes...")
        for idx, class_name in enumerate(tqdm(classes, desc="Indexing Classes")):
            self.label_map[idx] = class_name 
            class_path = os.path.join(root_dir, class_name)
            wav_files = glob.glob(os.path.join(class_path, "*.wav"))
            
            for wav in wav_files:
                self.files.append(wav)
                self.labels.append(idx)
        
        self.target_sample_rate = target_sample_rate
        self.num_samples = target_sample_rate * duration
        self.n_mels = n_mels

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = self.files[idx]
        label = self.labels[idx]
        
        # 这一步是最耗时的 (IO + FFT计算)，进度条主要就是为了等这一步
        try:
            signal, sr = librosa.load(file_path, sr=self.target_sample_rate)
        except Exception as e:
            # 容错处理：如果文件坏了，返回一个全0的静音
            signal = np.zeros(self.num_samples)
        
        if len(signal) > self.num_samples:
            signal = signal[:self.num_samples]
        else:
            padding = self.num_samples - len(signal)
            signal = np.pad(signal, (0, padding), mode='constant')
            
        mel_spectrogram = librosa.feature.melspectrogram(
            y=signal, sr=self.target_sample_rate, n_mels=self.n_mels
        )
        mel_spectrogram = librosa.power_to_db(mel_spectrogram, ref=np.max)
        
        spec_tensor = torch.tensor(mel_spectrogram, dtype=torch.float32).unsqueeze(0)
        return spec_tensor, label

# ==========================================
# 3. 准备数据
# ==========================================
print("Initializing Dataset...")
full_dataset = BirdAudioDataset(DATA_ROOT, SAMPLE_RATE, DURATION, N_MELS)

total_size = len(full_dataset)
train_size = int(0.8 * total_size)
val_size = int(0.1 * total_size)
test_size = total_size - train_size - val_size

train_dataset, val_dataset, test_dataset = random_split(full_dataset, [train_size, val_size, test_size])
print(f"Data Split -> Train: {train_size}, Val: {val_size}, Test: {test_size}")

# 增加 num_workers 可以让 CPU 多进程预读取数据，加速训练
# 但在 Windows 上如果报错，请改回 num_workers=0
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ==========================================
# 4. 模型定义 (保持不变)
# ==========================================
class SimpleAudioCNN(nn.Module):
    def __init__(self, num_classes):
        super(SimpleAudioCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.flatten = nn.Flatten()
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1)) 
        self.classifier = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = self.flatten(x)
        x = self.classifier(x)
        return x

num_classes = len(full_dataset.label_map)
model = SimpleAudioCNN(num_classes).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ==========================================
# 5. [修改重点] 带进度条的训练循环
# ==========================================
def train_one_epoch(epoch_index):
    model.train()
    running_loss = 0.0
    
    # -------------------------------------------------------
    # 使用 tqdm 包裹 train_loader
    # desc: 进度条左边的文字描述
    # unit: 单位，这里是 batch
    # -------------------------------------------------------
    pbar = tqdm(train_loader, desc=f"Epoch {epoch_index+1}/{EPOCHS}", unit="batch")
    
    for inputs, labels in pbar:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        # [酷炫功能] 实时在进度条尾部更新当前的 Loss 值
        # 这样你就不用等一整轮跑完才知道模型有没有在学东西
        pbar.set_postfix(loss=loss.item())
    
    # 一轮结束后打印平均 Loss
    avg_loss = running_loss / len(train_loader)
    # print(f" Epoch {epoch_index+1} Average Loss: {avg_loss:.4f}") 
    # (注：tqdm 已经占用了屏幕，这里print可能会打乱布局，tqdm会自动处理)

print("Start Training...")
for epoch in range(EPOCHS):
    train_one_epoch(epoch)

# ==========================================
# 6. [修改重点] 带进度条的测试
# ==========================================
print("\nEvaluating on Test Set...")
model.eval()
all_preds = []
all_labels = []

# 这里也加进度条，因为测试集如果很大，预测也要花时间
with torch.no_grad():
    for inputs, labels in tqdm(test_loader, desc="Testing", unit="batch"):
        inputs = inputs.to(DEVICE)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

# 计算指标
acc = accuracy_score(all_labels, all_preds)
print(f"\nFinal Accuracy: {acc:.4f}")
print(classification_report(all_labels, all_preds, target_names=[full_dataset.label_map[i] for i in range(num_classes)], zero_division=0))