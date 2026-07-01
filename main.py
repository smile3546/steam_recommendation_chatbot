import sys
import os
import subprocess

def print_usage():
    print("=" * 50)
    print("SteamPulse AI 專案中央主控制台")
    print("=" * 50)
    print("使用說明: python main.py [指令]")
    print("\n可選指令:")
    print("  pipeline    : 啟動 Kaggle 自動化資料下載、清洗與特徵整合")
    print("  cli-test    : 啟動終端機模式的推薦與情感分析單元測試")
    print("  ui          : 啟動 Streamlit 網頁聊天助理介面")
    print("=" * 50)

def main():
    if len(sys.argv) < 2:
        print_usage()
        return

    command = sys.argv[1].lower().strip()

    if command == "pipeline":
        print("正在啟動資料管道模組 (src/data_pipeline.py)...")
        subprocess.run([sys.executable, "-m", "src.data_pipeline"])

    elif command == "cli-test":
        print("正在啟動後端整合單元測試...")
        import pandas as pd
        from src.recommender import GameRecommender
        from src.sentiment_analyzer import SteamSentimentAnalyzer

        if not os.path.exists("data/merged_games.csv"):
            print("錯誤: 找不到 data/merged_games.csv，請先執行 python main.py pipeline")
            return

        print("正在加載 12.5 萬筆特徵矩陣...")
        df = pd.read_csv("data/merged_games.csv", low_memory=False)
        recommender = GameRecommender(df)
        analyzer = SteamSentimentAnalyzer()

        # 動態獲取資料庫中最熱門的第一款遊戲，確保測試資料絕對存在
        all_games = recommender.get_all_game_names()
        if not all_games:
            print("錯誤: 資料庫內無有效遊戲數據。")
            return
            
        test_game = all_games[0]
        print(f"\n測試目標遊戲: 【{test_game}】")
        recs = recommender.get_recommendations(test_game, top_n=3)

        if not recs:
            print("提示: 推薦引擎未檢索到相關特徵遊戲，可能該遊戲在資料庫中無相似類型標籤。")
            return

        print(f"\n推薦模組與輿情模組串接結果:")
        for idx, r in enumerate(recs, 1):
            rep = analyzer.calculate_reputation(r['positive'], r['negative'])
            print(f"  {idx}. {r['name']} ({r['genres']})")
            print(f"     狀態: {rep['status']} | 標籤: {rep['label']} | 好評率: {rep['score']*100:.1f}%")

    elif command == "ui":
        print("正在透過 Streamlit 部署網頁智慧助理服務...")
        subprocess.run(["streamlit", "run", "app.py"])

    else:
        print(f"未知的指令: '{command}'")
        print_usage()

if __name__ == "__main__":
    main()