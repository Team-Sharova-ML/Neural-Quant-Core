import pandas as pd
import numpy as np
from src.features import FeatureFactory
from src.vsa import VSAEngine
from src.meta_model import MetaLabelingModel
from src.data_loader import DataLoader

if __name__ == "__main__":
    print("--- 🚀 Neural-Quant-Core Demo ---")
    
    # 1. Load Data
    # Пробуем скачать BTCUSDT (Binance -> Yahoo -> Synthetic)
    df = DataLoader.get_crypto_data('BTCUSDT')
    
    # 2. Feature Engineering
    print("[2] Generating Quant Features (GARCH, Hurst)...")
    ff = FeatureFactory(df)
    df_enriched = ff.add_statistical_features().add_technical_indicators().add_fractal_features().get_data()
    
    # 3. VSA Analysis
    print(f"[3] Running VSA Engine on {len(df_enriched)} candles...")
    vsa = VSAEngine(df_enriched)
    vsa_signals = vsa.detect_anomalies()
    
    # 4. Meta-Labeling
    print("[4] Training Meta-Model (Signal Filtering)...")
    
    features = df_enriched.drop(columns=['close', 'open', 'high', 'low', 'volume'])
    
    # Цель: цена закрытия завтра > цены закрытия сегодня
    target = (df_enriched['close'].shift(-1) > df_enriched['close']).astype(int).iloc[:-1]
    features = features.iloc[:-1]
    
    # Очистка от NaN, которые могли возникнуть при сдвиге
    valid_idx = features.index.intersection(target.index)
    features = features.loc[valid_idx]
    target = target.loc[valid_idx]
    
    meta = MetaLabelingModel()
    score = meta.train_walk_forward(features, target)
    
    print("-" * 40)
    print(f"✅ System Ready.")
    print(f"🔹 Data Source Check: {len(df)} candles loaded.")
    print(f"🔹 Model Performance (Walk-Forward ROC-AUC): {score:.4f}")
    
    if score > 0.53:
        print("   -> Market pattern detected. Strategy has potential edge.")
    else:
        print("   -> Market is highly efficient (Random Walk regime).")
    print("-" * 40)