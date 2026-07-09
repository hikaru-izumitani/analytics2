import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# --- 1. マスク対応版 MiniTransformer ---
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
        
        # カンニング防止：未来のトークンを見えなくするマスク（下三角行列）を作成
        # これにより、モデルは「過去の文字だけ」をヒントに次の文字を予測します
        mask = torch.triu(torch.full((seq_len, seq_len), float('-inf'), device=x.device), diagonal=1)
        
        # maskを指定してトランスフォーマーを実行
        out = self.transformer_encoder(out, mask=mask, is_causal=True)
        logits = self.fc_out(out)
        return logits

# --- 2. ハイパーパラメータ設定 ---
# 語彙: 0=パディング, 1=開始合図(SOS), 2=終了合図(EOS), 3~28=アルファベットA~Z (計29種類)
VOCAB_SIZE = 29  
D_MODEL = 256
NHEAD = 8
NUM_LAYERS = 3
MAX_SEQ_LEN = 7  # 入力3文字 + SOS + 出力3文字 = 計7文字
BATCH_SIZE = 32
EPOCHS = 100       # 15回ほど学習させます
LEARNING_RATE = 0.0005

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 3. 法則性のある「トイ・データセット」の自作 ---
# タスク: [A, B, C, SOS] -> [B, C, SOS, C] データをずらして「次を予測」させる
# 最終的に、SOS（1）の後に、逆順になった「C, B, A」を予測できれば成功！

print("データを生成中...")
num_samples = 2000
X_list, Y_list = [], []

for _ in range(num_samples):
    # 3つランダムにアルファベット（ID: 3~28）を選ぶ (例: [5, 12, 8])
    seq = torch.randint(3, VOCAB_SIZE, (3,)).tolist()
    reversed_seq = list(reversed(seq)) # 反転させる (例: [8, 12, 5])
    
    # 入力データ: [文字1, 文字2, 文字3, SOS, 反転1, 反転2, 反転3]
    # ターゲット: [文字2, 文字3, SOS, 反転1, 反転2, 反転3, EOS]
    # ※1マスずらして次の文字を予測させるのがGPTなどの標準スタイルです
    x = seq + [1] + reversed_seq[:-1]
    y = seq[1:] + [1] + reversed_seq
    
    X_list.append(x)
    Y_list.append(y)

X_data = torch.tensor(X_list)
Y_data = torch.tensor(Y_list)

dataset = TensorDataset(X_data, Y_data)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# --- 4. 初期化 ---
model = MiniTransformer(VOCAB_SIZE, D_MODEL, NHEAD, NUM_LAYERS, MAX_SEQ_LEN).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --- 5. トレーニングループ ---
print("トレーニングを開始します...\n")
model.train()

for epoch in range(EPOCHS):
    total_loss = 0
    for batch_x, batch_y in dataloader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        
        optimizer.zero_grad()
        output = model(batch_x)
        
        loss = criterion(output.view(-1, VOCAB_SIZE), batch_y.view(-1))
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    avg_loss = total_loss / len(dataloader)
    print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {avg_loss:.4f}")

# --- 6. 本当に予測できるかテスト ---
print("\n--- 学習完了！モデルのテストを行います ---")
model.eval()

# テスト入力: [A, B, C, SOS] を模したID列 (例: D, E, F)
# アルファベットの4, 5, 6番目。IDに直すと 6, 7, 8
test_input = torch.tensor([[6, 7, 8, 1]]).to(device) 
print(f"モデルへの入力 (D, E, F, SOS): {test_input.tolist()[0]}")

# 1文字ずつ予測して後ろにくっつけていく（自動回帰生成）
with torch.no_grad():
    for _ in range(3): # 残りの3文字（反転した文字）を予測
        preds = model(test_input) # 予測を実行
        next_token_logits = preds[0, -1, :] # 一切最後の文字の予測結果を取得
        next_token = torch.argmax(next_token_logits).item() # 最も確率の高いIDを選択
        
        # 予測された文字を後ろに結合して次の入力にする
        test_input = torch.cat([test_input, torch.tensor([[next_token]]).to(device)], dim=1)

print(f"モデルの最終出力（SOS以降に注目）: {test_input.tolist()[0]}")