"""Reproduce los modelos del notebook de modelado y guarda sus predicciones sobre el período de prueba.

Usa la misma configuración que `notebooks/Modelado_911_Calls_Montgomery.ipynb`:
  - Prueba: últimas 720 horas. SARIMA(2,0,1)(1,1,1,24) con los últimos 90 días del entrenamiento.
  - SARIMAX: el mismo SARIMA + 6 dummies de día de semana.
  - Prophet: configuración base (P1), entrenado con todo el entrenamiento.
  - LSTM: 168 h -> 24 h, normalización por ventana, 3 épocas, ensamble de 5 semillas; a ciegas y actualizada cada 24 h.

Salida (en --out):
  - test_preds.csv: valor real y predicción de cada modelo por hora de la prueba (más los IC de SARIMA y Prophet).
  - sarima_resid.csv: residuos del SARIMA en el entrenamiento.

Tarda ~6 minutos en CPU (casi todo es la LSTM). Los RMSE que imprime al final deben coincidir con el notebook.

Uso (desde la raíz del proyecto):
    python scripts/predicciones_test.py
    python scripts/predicciones_test.py --csv data/911.csv --out data/predicciones
"""
import argparse, logging, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
logging.getLogger('cmdstanpy').setLevel(logging.ERROR)
logging.getLogger('prophet').setLevel(logging.ERROR)
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
import torch, torch.nn as nn

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument('--csv', default='data/911.csv', help='dataset original (default: data/911.csv)')
parser.add_argument('--out', default='data/predicciones', help='carpeta de salida (default: data/predicciones)')
args = parser.parse_args()
csv, out = args.csv, args.out
os.makedirs(out, exist_ok=True)
df = pd.read_csv(csv); df['timeStamp'] = pd.to_datetime(df['timeStamp'])
df = df.drop(columns=['e']).drop_duplicates()
h = df.set_index('timeStamp').resample('h').size().rename('n_calls').astype(float)
train, test = h.iloc[:-720], h.iloc[-720:]
st = train.iloc[-2160:]

# SARIMA
fit = SARIMAX(st, order=(2, 0, 1), seasonal_order=(1, 1, 1, 24), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
fc = fit.get_forecast(720)
res = pd.DataFrame({'real': test.values, 'sarima': fc.predicted_mean.values,
                    'sarima_lo': fc.conf_int().iloc[:, 0].values, 'sarima_hi': fc.conf_int().iloc[:, 1].values,
                    'naive24': h.shift(24).loc[test.index].values, 'naive168': h.shift(168).loc[test.index].values},
                   index=test.index)
fit.resid.rename('resid').to_frame().to_csv(out + '/sarima_resid.csv')

# SARIMAX + día de semana
def dow(idx):
    return pd.DataFrame({f'd{d}': (idx.day_of_week == d).astype(float) for d in range(1, 7)}, index=idx)
fx = SARIMAX(st, exog=dow(st.index), order=(2, 0, 1), seasonal_order=(1, 1, 1, 24), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
res['sarimax'] = fx.get_forecast(720, exog=dow(test.index)).predicted_mean.values
print('sarima/sarimax ok', flush=True)

# Prophet base
m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True)
m.fit(pd.DataFrame({'ds': train.index, 'y': train.values}))
np.random.seed(42)
pf = m.predict(pd.DataFrame({'ds': test.index}))
res['prophet'], res['prophet_lo'], res['prophet_hi'] = pf['yhat'].values, pf['yhat_lower'].values, pf['yhat_upper'].values
print('prophet ok', flush=True)

# LSTM (normalización por ventana, 3 épocas, ensamble de 5 semillas)
L, H = 168, 24
def cal(idx):
    hr, dw = idx.hour.values, idx.day_of_week.values
    return np.stack([np.sin(2*np.pi*hr/24), np.cos(2*np.pi*hr/24), np.sin(2*np.pi*dw/7), np.cos(2*np.pi*dw/7)], 1).astype(np.float32)
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.lstm = nn.LSTM(5, 64, batch_first=True); s.head = nn.Linear(64, H)
    def forward(s, x):
        o, _ = s.lstm(x); return s.head(o[:, -1])
mu, sd = train.mean(), train.std()
def inp(w):
    z = (np.asarray(w, float) - mu) / sd; off = z.mean(); return z - off, off
y, c = train.values, cal(train.index)
X, Y = [], []
for t in range(L, len(y) - H + 1):
    z, off = inp(y[t-L:t]); X.append(np.column_stack([z, c[t-L:t]])); Y.append((y[t:t+H]-mu)/sd - off)
X, Y = torch.tensor(np.array(X), dtype=torch.float32), torch.tensor(np.array(Y), dtype=torch.float32)
def block(model, w, idx):
    z, off = inp(w)
    with torch.no_grad():
        return (model(torch.tensor(np.column_stack([z, cal(idx)])[None], dtype=torch.float32)).numpy()[0] + off) * sd + mu
fixed, rolling = [], []
for seed in range(5):
    torch.manual_seed(seed); model = Net(); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    for ep in range(3):
        model.train(); perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 256):
            b = perm[i:i+256]; opt.zero_grad(); loss = nn.functional.mse_loss(model(X[b]), Y[b]); loss.backward(); opt.step()
    model.eval()
    vals = list(train.values[-L:]); fidx = train.index[-L:].append(test.index); pf_, pr_ = [], []
    for s0 in range(0, 720, H):
        b = block(model, vals[-L:], fidx[s0:s0+L]); pf_.extend(b); vals.extend(b)
        t = h.index.get_loc(test.index[s0]); pr_.extend(block(model, h.values[t-L:t], h.index[t-L:t]))
    fixed.append(pf_[:720]); rolling.append(pr_[:720])
    print('lstm seed', seed, flush=True)
res['lstm'] = np.mean(fixed, 0); res['lstm_rolling'] = np.mean(rolling, 0)
res.to_csv(out + '/test_preds.csv')
rm = lambda col: np.sqrt(((res[col] - res['real'])**2).mean())
print({k: round(rm(k), 3) for k in ['naive24', 'naive168', 'sarima', 'sarimax', 'prophet', 'lstm', 'lstm_rolling']})
