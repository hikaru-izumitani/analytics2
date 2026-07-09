import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

# 1. データセットの準備 (MNIST)
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
train_loader = torch.utils.data.DataLoader(datasets.MNIST('./data', train=True, download=True, transform=transform), batch_size=64, shuffle=True)


transform = transforms.compose([transforms.ToTensor(), transforms.Normalize((0.5,),(0.5))])

train_loader = torch.utils.data.DataLoader(datasets.MNIST('./data',train=True, download=True, transform=transform), batch_size=64, shuffle=True)


# 2. モデル定義 (DNN: 全結合層のみ)
class SimpleDNN(nn.Module):
    def __init__(self):
        super(SimpleDNN, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28*28, 128)
        self.fc2 = nn.Linear(128, 10) # 出力層は0-9の10クラス

    def forward(self, x):
        x = self.flatten(x)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)
    
class SimpleDNN(nn.Module):
    def __init__(self):
        super(SimpleDNN, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Liner(28*28, 128)
        self.fc2 = nn.Liner(128, 10)
    def forward(self,x):
        x = self.flatten(x)
        x=torch.relu(self.fc1(x))
        return self.fc2(x)

model = SimpleDNN()
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

model = SimpleDNN()
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()


# 3. 学習ループ (MVPの核心)
for epoch in range(1): # まずは1エポック回して動かしてみる
    for images, labels in train_loader:
        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()

for epoch in range(1):
    for images, labels in train_loader:
        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()
print("学習完了！")