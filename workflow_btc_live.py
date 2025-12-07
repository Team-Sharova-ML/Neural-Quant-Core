import pandas as pd
import numpy as np
import lightgbm as lgb
from ta.trend import EMAIndicator, ADXIndicator
from ta.momentum import RSIIndicator
from ta.volatility import AverageTrueRange
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score
import warnings
from tqdm import tqdm

# Импортируем наш надежный загрузчик
from src.data_loader import DataLoader

warnings.filterwarnings('ignore')

# ==========================================
# 1. FEATURE ENGINEERING (На лету)
# ==========================================
def prepare_data(ticker='BTCUSDT'):
    print(f"\n--- [1] Loading Real Data for {ticker} ---")
    # Качаем дневки за 4 года
    df = DataLoader.get_crypto_data(ticker, interval='1d', limit=1500)
    
    print("--- [2] Calculating Advanced Features ---")
    # 1. Log Returns & Volatility
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    df['volatility'] = df['log_return'].rolling(20).std()
    
    # 2. Trends (EMA)
    df['ema_short'] = EMAIndicator(df['close'], window=20).ema_indicator()
    df['ema_long'] = EMAIndicator(df['close'], window=50).ema_indicator()
    
    # 3. Momentum & RSI
    df['rsi'] = RSIIndicator(df['close']).rsi()
    # Моментум за 3 месяца (для крипты 90 дней)
    df['momentum'] = df['close'].pct_change(90)
    
    # 4. Market Regime (ADX)
    adx = ADXIndicator(df['high'], df['low'], df['close'], window=14)
    df['adx'] = adx.adx()
    
    # 5. VSA Features (Spread, Volume relative)
    df['spread'] = df['high'] - df['low']
    df['vol_ma'] = df['volume'].rolling(20).mean()
    df['rel_vol'] = df['volume'] / df['vol_ma']
    
    df.dropna(inplace=True)
    return df

# ==========================================
# 2. VSA ENGINE (Твоя логика)
# ==========================================
class VSAEngine:
    def __init__(self, df):
        self.df = df.copy()
        
    def detect_signals(self):
        df = self.df
        # Logic from your V2.4
        is_down = df['close'] < df['open']
        is_up = df['close'] > df['open']
        
        # Pattern: Selling Climax (Panic Bottom)
        # High Vol + Wide Spread + Down bar + Close off lows
        df['p_selling_climax'] = np.where(
            is_down & 
            (df['rel_vol'] > 2.0) & 
            (df['spread'] > df['spread'].rolling(20).mean() * 1.5) &
            ((df['close'] - df['low']) / df['spread'] > 0.4),
            1, 0
        )
        
        # Pattern: No Supply (Test)
        # Down bar + Low Vol + Narrow Spread
        df['p_no_supply'] = np.where(
            is_down &
            (df['rel_vol'] < 0.8) &
            (df['spread'] < df['spread'].rolling(20).mean() * 0.8),
            1, 0
        )
        
        # Combine signals (Simple OR logic for demo)
        df['primary_signal'] = df['p_selling_climax'] + df['p_no_supply']
        # Оставляем только те строки, где есть сигнал
        return df[df['primary_signal'] > 0].copy()

# ==========================================
# 3. META-LABELING (Твой ML)
# ==========================================
def run_meta_labeling(full_df, signals_df):
    print("\n--- [3] Running Walk-Forward Meta-Labeling ---")
    
    # 1. Labeling (Разметка учителя)
    # Если купили по сигналу, выросла ли цена через 3 дня?
    HORIZON = 3
    # Берем индексы сигналов и смотрим в будущее в полном датафрейме
    labels = []
    valid_signals = []
    
    for idx in signals_df.index:
        try:
            loc = full_df.index.get_loc(idx)
            if loc + HORIZON >= len(full_df): continue
            
            entry = full_df.iloc[loc]['close']
            exit_ = full_df.iloc[loc + HORIZON]['close']
            
            # Target: Profit > 1% (с учетом комиссий)
            if (exit_ / entry) - 1 > 0.01:
                labels.append(1)
            else:
                labels.append(0)
            valid_signals.append(idx)
        except:
            continue
            
    # Формируем ML датасет
    X = full_df.loc[valid_signals][['volatility', 'rsi', 'adx', 'rel_vol', 'momentum']]
    y = pd.Series(labels, index=X.index)
    
    print(f"Total Signals to Analyze: {len(X)}")
    print(f"Class Balance (Wins/Losses): {y.mean():.2%}")
    
    if len(X) < 50:
        print("Not enough signals for ML training.")
        return
    
    # 2. Walk-Forward Validation
    tscv = TimeSeriesSplit(n_splits=4)
    model = lgb.LGBMClassifier(n_estimators=50, max_depth=3, verbose=-1)
    
    scores = []
    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        if len(np.unique(y_train)) < 2: continue # Skip if only 1 class
        
        model.fit(X_train, y_train)
        preds = model.predict_proba(X_test)[:, 1]
        
        try:
            score = roc_auc_score(y_test, preds)
            scores.append(score)
            print(f"Fold ROC-AUC: {score:.4f}")
        except:
            pass
            
    print(f"\n🔹 MEAN ROC-AUC: {np.mean(scores):.4f}")
    if np.mean(scores) > 0.55:
        print("🚀 STRATEGY HAS ALPHA! (Confirmed on Real Data)")
    else:
        print("📉 Market is noisy. Need more features.")

if __name__ == "__main__":
    # 1. Get Data
    df = prepare_data('BTCUSDT')
    
    # 2. Find VSA Patterns
    signals = VSAEngine(df).detect_signals()
    
    if signals.empty:
        print("No VSA patterns found with current params.")
    else:
        # 3. Apply ML Filter
        run_meta_labeling(df, signals)