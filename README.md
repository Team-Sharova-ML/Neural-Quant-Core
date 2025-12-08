# Neural-Quant-Core 🧠

**Institutional-grade Algorithmic Trading Framework** combining Volume Spread Analysis (VSA) with Machine Learning (Meta-Labeling) for robust financial time-series forecasting.

> **Status:** Active Development / B2B Integration Ready
> **Architecture:** Modular Python Monolith

## 🔥 Core Features

### 1. Advanced Feature Engineering (`src/features.py`)
Implementation of institutional metrics rarely found in public libraries:
*   **GARCH Volatility Modeling:** Forecasting variance using ARCH models.
*   **Fractal Analysis:** Hurst Exponent calculation to detect Trend vs. Mean Reversion regimes.
*   **Graph Centrality:** NetworkX integration to analyze asset correlations.
*   **Cyclical Time Encoding:** Sin/Cos transformation for ML-ready time features.

### 2. VSA Signal Engine (`src/vsa.py`)
Digitized Wyckoff logic to detect "Smart Money" footprints:
*   **Pattern Recognition:** Selling Climax, No Supply, Upthrust, Spring.
*   **Adaptive Weighting:** Dynamic pattern scoring based on historical Profit Factor.
*   **Market Regime Filter:** ADX + EMA trend filtering.

### 3. Meta-Labeling (`src/meta_model.py`)
Implementation of **Marcos López de Prado's** methodology:
*   **Primary Model:** Generates high-recall trade signals (VSA/Momentum).
*   **Secondary (Meta) Model:** LightGBM classifier filters false positives based on volatility and regime features.
*   **Walk-Forward Validation:** Strict non-lookahead training pipeline.

## 🛠 Tech Stack
*   **Core:** Python 3.10, Pandas, NumPy
*   **ML:** LightGBM, TensorFlow (LSTM + Attention), Scikit-learn
*   **Econometrics:** Arch, Hurst
*   **Infrastructure:** Asyncio (ready), Docker (ready)

## 🚀 Usage

```python
from src.features import FeatureFactory
from src.vsa import VSAEngine
from src.meta_model import MetaLabelingModel

# 1. Generate Advanced Features
ff = FeatureFactory(data)
df_features = ff.add_statistical_features().add_fractal_features().get_data()

# 2. Detect Anomalies
vsa = VSAEngine(df_features)
signals = vsa.run()

# 3. Filter with ML (Meta-Labeling)
meta_model = MetaLabelingModel()
final_signals = meta_model.predict(signals)
```

### 📊 Performance Benchmark (Live Data)
Running `workflow_btc_live.py` on BTC/USDT (Binance Public Data):

| Metric | Result | Note |
| :--- | :--- | :--- |
| **Asset** | BTC-USDT | 1D Candles |
| **Strategy** | VSA (Selling Climax) + Meta-Labeling | Long Only |
| **ROC-AUC (Mean)** | **0.5870** | Positive Statistical Edge |
| **Best Fold AUC** | **0.7366** | Strong signal detection in trending regime |

> *The system demonstrates capability to filter false signals using LightGBM meta-model, achieving >58% AUC on unseen data.*


## 📩 Contact
Developed by Team Sharova ML.
Open for B2B contracts (Quant Development, Strategy Audits).
Contact: Pm.yulia.sharova@proton.me
