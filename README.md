## 系統核心工作流架構

系統從玩家輸入到最終生成的完整生命週期如下：

```text
[玩家輸入中文需求] 
       │
       ▼
 階段 1：Chatbot 模組 (Gemini) ───► 提取出結構化數據 {"possible_en_names": [...], "tags": [...]}
       │
       ▼
 階段 2：資料庫檢索 (app.py + Recommender)
       ├── 優先執行：英文名稱模糊比對 (.str.contains) ──► 撈出系列作
       └── 備援執行：Genres & Tags 交集矩陣運算 ────► 補足推薦名額
       │
       ▼
 [質量過濾與加權排序] ──► 篩選評論數 > 1000 ──► 計算混合得分 (Final Score)
       │
       ▼
 階段 3：輿情分析與組裝 ──► 分析輸入情緒 (TextBlob) ──► 撈取好評/負評比率
       │
       ▼
 [LLM 報告生成] ──► 依據融合 Prompt 規格 ──► 輸出無死板標題的沉浸式對話報告
```

## 檔案架構與模組職責

```text
steam_recommendation_chatbot/
├── data/
│   └── merged_games.csv       # 資料管道生成的 12.5 萬筆核心特徵資料庫
├── src/
│   ├── __init__.py            # 保持完全空白，防範模組間的循環引用 (Circular Import)
│   ├── chatbot.py             # 核心邏輯層：管理 Gemini 互動、結構化意圖提取與最終報告生成
│   ├── data_pipeline.py       # 資料管道層：Kaggle 資料下載、跨資料集 Left Join 整合與欄位校正
│   ├── recommender.py         # 推薦引擎層：資料清洗、特徵工程、計算基礎特徵矩陣
│   └── sentiment_analyzer.py  # 輿情分析層：計算 Steam 口碑指標（如極度好評）與使用者輸入情緒
├── .env                       # 環境變數設定檔（存放 API 金鑰，已加入 .gitignore）
├── .gitignore                 # Git 忽略清單（防範敏感資料與大檔案上傳）
├── app.py                     # 展示介面層：Streamlit 網頁聊天助理，負責數據調度與 UI 渲染
├── main.py                    # 中央主控制台：專案總入口，支援 CLI 模式、Pipeline 與 UI 調度
└── requirements.txt           # 專案依賴套件清單
```

## 核心演算法公式

推薦引擎在進行標籤篩選時，最終採用以下混合得分公式對符合過濾條件的遊戲進行降序排序：

$$\text{Final Score} = (\text{Match Score} \times 0.5) + (\text{Sentiment Score} \times 0.3) + (\text{Popularity Score} \times 0.2)$$

* **Match Score (需求命中率)：** 使用者特徵關鍵字與遊戲 genres、tags 欄位匹配數量的歸一化得分。
* **Sentiment Score (玩家好評率)：** 計算公式為：`positive_reviews / (positive_reviews + negative_reviews)`。
* **Popularity Score (熱門度基數)：** 將總評論數進行對數壓縮後歸一化：`log1p(total_reviews) / max(log1p(total_reviews))`。

## 環境建置與快速啟動

### 1. 複製專案與建立環境

```bash
# 複製專案
git clone [https://github.com/smile3546/steam_recommendation_chatbot.git](https://github.com/smile3546/steam_recommendation_chatbot.git)
cd steam_recommendation_chatbot

# 建立並啟用 Python 虛擬環境
python3 -m venv venv
source venv/bin/activate

# 升級 pip 並安裝專案依賴
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. 環境變數設定

```bash
touch .env
```

編輯 `.env` 並寫入你的 Gemini API 金鑰：

```text
GOOGLE_API_KEY=your_actual_gemini_api_key_here
```

### 3. 啟動大數據資料管道 (Data Pipeline)

本專案的資料集包含跨資料集的整合清洗，請先透過 `main.py` 中央主控制台下載並整合 Kaggle 資料：

```bash
python main.py pipeline
```

該指令會自動調用 `kagglehub` 下載兩個熱門 Steam 資料集，進行 Left Join 跨表整合、修正欄位錯格（如部分 real_name 被日期覆蓋之問題），並輸出完整的 `data/merged_games.csv`。

### 4. 啟動 Streamlit 智慧助理介面

執行以下指令部署並啟動網頁服務：

```bash
python main.py ui
```

啟動成功後，終端機會顯示存取網址，預設為 `http://localhost:8501`。開啟瀏覽器即可進行多維對話檢索測試。