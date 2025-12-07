import pandas as pd
import numpy as np

class VSAEngine:
    """
    Volume Spread Analysis (VSA) Logic Core.
    Detects market anomalies: Effort vs Result.
    """
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        
    def _calc_spread(self):
        self.df['spread'] = self.df['high'] - self.df['low']
        self.df['close_pos'] = (self.df['close'] - self.df['low']) / self.df['spread'].replace(0, 1)
        self.df['vol_mean'] = self.df['volume'].rolling(20).mean()
        self.df['spread_mean'] = self.df['spread'].rolling(20).mean()

    def detect_anomalies(self):
        self._calc_spread()
        
        df = self.df
        is_down = df['close'] < df['close'].shift(1)
        is_up = df['close'] > df['close'].shift(1)
        
        # Pattern 1: Selling Climax (Panic Selling -> Reversal)
        # Logic: Huge Volume + Wide Spread + Close off lows
        df['sig_selling_climax'] = np.where(
            is_down & 
            (df['volume'] > 2.0 * df['vol_mean']) & 
            (df['spread'] > 1.5 * df['spread_mean']) &
            (df['close_pos'] > 0.4), 
            1, 0
        )

        # Pattern 2: No Supply (Lack of sellers)
        # Logic: Down bar + Low Volume + Narrow Spread
        df['sig_no_supply'] = np.where(
            is_down &
            (df['volume'] < df['vol_mean']) &
            (df['spread'] < 0.8 * df['spread_mean']),
            1, 0
        )
        
        return df[['close', 'volume', 'sig_selling_climax', 'sig_no_supply']]