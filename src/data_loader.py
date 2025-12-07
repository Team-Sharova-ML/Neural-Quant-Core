import yfinance as yf
import pandas as pd
import numpy as np
import requests
from datetime import datetime

class DataLoader:
    """
    Robust Data Fetcher.
    Strategy: Binance API (Direct) -> Yahoo Finance (Backup) -> Synthetic (Offline).
    """
    
    @staticmethod
    def get_crypto_data(symbol='BTCUSDT', interval='1d', limit=1000):
        """
        Attempts to fetch data from Binance Public API (No keys required).
        Best for Crypto assets.
        """
        print(f"[Data] Trying Binance API for {symbol}...")
        url = "https://api.binance.com/api/v3/klines"
        params = {
            'symbol': symbol,
            'interval': interval,
            'limit': limit
        }
        
        try:
            # Таймаут 5 секунд, чтобы не висеть долго
            response = requests.get(url, params=params, timeout=5)
            response.raise_for_status()
            data = response.json()
            
            # Парсинг ответа Binance: [Open Time, Open, High, Low, Close, Volume, ...]
            df = pd.DataFrame(data, columns=[
                'timestamp', 'open', 'high', 'low', 'close', 'volume',
                'close_time', 'q_asset_vol', 'num_trades', 'taker_base_vol', 'taker_quote_vol', 'ignore'
            ])
            
            # Типизация
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            cols = ['open', 'high', 'low', 'close', 'volume']
            df[cols] = df[cols].astype(float)
            
            df.set_index('timestamp', inplace=True)
            print(f"[Data] Success: Loaded {len(df)} candles from Binance.")
            return df[cols]
            
        except Exception as e:
            print(f"[Warning] Binance API failed: {e}")
            # Если Binance не ответил, пробуем Yahoo
            return DataLoader.get_yahoo_data(symbol)

    @staticmethod
    def get_yahoo_data(ticker: str, start_date: str = '2020-01-01') -> pd.DataFrame:
        """
        Backup source: Yahoo Finance.
        Adapts ticker names (BTCUSDT -> BTC-USD).
        """
        # Адаптация тикера для Yahoo
        if 'USDT' in ticker:
            ticker = ticker.replace('USDT', '-USD')
            
        print(f"[Data] Trying Yahoo Finance for {ticker}...")
        try:
            # Добавляем auto_adjust=True чтобы убрать warning
            df = yf.download(ticker, start=start_date, progress=False, auto_adjust=True)
            
            if df.empty:
                raise ValueError("Yahoo returned empty data (blocked?)")

            # Приводим колонки к нижнему регистру
            df.columns = [c.lower() for c in df.columns]
            
            # Важный фикс для новых версий yfinance (убираем мультииндекс)
            if isinstance(df.columns, pd.MultiIndex):
                # Если колонки вида (Price, Ticker), берем только уровень Price
                df.columns = df.columns.get_level_values(0)

            # Проверка колонок
            required = ['open', 'high', 'low', 'close', 'volume']
            # Если вдруг Yahoo вернул 'adj close' вместо 'close'
            if 'close' not in df.columns and 'adj close' in df.columns:
                df.rename(columns={'adj close': 'close'}, inplace=True)
                
            df = df[required]
            print(f"[Data] Success: Loaded {len(df)} candles from Yahoo.")
            return df
            
        except Exception as e:
            print(f"[Warning] Yahoo Finance failed: {e}")
            return DataLoader.generate_mock_data()

    @staticmethod
    def generate_mock_data(n=1000):
        """Generates synthetic data if everything else fails (Offline Mode)"""
        print("[Data] All sources failed. Generating Synthetic Data.")
        date_rng = pd.date_range(start='1/1/2023', periods=n, freq='D')
        df = pd.DataFrame(index=date_rng)
        
        # Синусоида для красивого графика
        x = np.linspace(0, 50, n)
        trend = np.sin(x) * 2000 + np.linspace(20000, 60000, n)
        noise = np.random.normal(0, 500, n)
        
        df['close'] = trend + noise
        df['open'] = df['close'].shift(1).fillna(df['close'])
        df['high'] = df[['open', 'close']].max(axis=1) + abs(np.random.normal(0, 200, n))
        df['low'] = df[['open', 'close']].min(axis=1) - abs(np.random.normal(0, 200, n))
        df['volume'] = np.abs(df['close'].diff()) * 100 + 10000
        
        return df