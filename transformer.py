import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# --- 1. 先ほどのモデル定義（そのまま使用） ---
class MiniTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, max_seq_len):
        super(MiniTransformer, self).__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(d_model, vocab_size)
        
    def forward(self, x):
        batch_size, seq_len = x.shape
        positions = torch.arange(0, seq_len, device=x.device).unsqueeze(0).expand(batch_size, seq_len)
        out = self.token_embedding(x) + self.pos_embedding(positions)
        out = self.transformer_encoder(out)
        logits = self.fc_out(out)
        return logits

# --- 2. ハイパーパラメータの設定 ---
VOCAB_SIZE = 1000
D_MODEL = 64
NHEAD = 4
NUM_LAYERS = 2
MAX_SEQ_LEN = 10  # 今回は10単語の入力にします
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001

# GPUが使えるならGPUを、なければCPUを使う設定
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 3. トレーニング用ダミーデータの準備 ---
# 本来はここにテキストデータをトークナイズ（数値化）した物が入ります
# ここでは1000サンプルのダミー文章（長さ10）を作ります
num_samples = 1000
X_data = torch.randint(0, VOCAB_SIZE, (num_samples, MAX_SEQ_LEN))

# 簡単なタスクとして「直前の単語の次のIDを予測する（シフトしたデータ）」をターゲットにします
# 本来の言語モデル（GPTなど）は、入力 X に対し、1マス右にずれたものを予測させます
Y_data = torch.randint(0, VOCAB_SIZE, (num_samples, MAX_SEQ_LEN)) 

dataset = TensorDataset(X_data, Y_data)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# --- 4. モデル、損失関数、最適化関数の初期化 ---
model = MiniTransformer(VOCAB_SIZE, D_MODEL, NHEAD, NUM_LAYERS, MAX_SEQ_LEN).to(device)

# 損失関数：多クラス分類なのでクロスエントロピーを使用
criterion = nn.CrossEntropyLoss()

# 最適化関数：Transformerでよく使われるAdamを使用
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --- 5. トレーニングループ ---
print("トレーニングを開始します...\n")
model.train()  # モデルを訓練モードに設定

for epoch in range(EPOCHS):
    total_loss = 0
    
    for batch_x, batch_y in dataloader:
        # データを適切なデバイス（GPU/CPU）に送る
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        
        # 1. 勾配の初期化
        optimizer.zero_grad()
        
        # 2. 順伝播（フォワードプロパゲーション）
        output = model(batch_x)  # 形状: (batch_size, seq_len, vocab_size)
        
        # CrossEntropyLossの入力形式に合わせるため形状を変形（flatten）
        # output: (batch_size * seq_len, vocab_size)
        # batch_y: (batch_size * seq_len)
        loss = criterion(output.view(-1, VOCAB_SIZE), batch_y.view(-1))
        
        # 3. 逆伝播（バックプロパゲーション）で勾配を計算
        loss.backward()
        
        # 4. パラメータの更新
        optimizer.step()
        
        total_loss += loss.item()
    
    # 1エポックごとの平均損失を表示
    avg_loss = total_loss / len(dataloader)
    print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {avg_loss:.4f}")

print("\nトレーニングが完了しました！")