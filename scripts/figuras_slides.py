"""Genera las figuras de la presentación (docs/TP_911_Montgomery_v3.pptx) con un estilo uniforme.

Cada figura se genera al tamaño exacto (en pulgadas) del espacio que ocupa en su slide, así el texto se ve del mismo
tamaño en toda la presentación. Colores fijos por entidad (paleta validada para daltonismo y contraste):
SARIMA rojo, Prophet azul, LSTM ámbar, SARIMAX verde, real negro, ingenuos gris; EMS/Traffic/Fire como en la slide 4.

Dos grupos de figuras:
  - eda:     solo necesita el dataset (slides 3 a 8 y 11).
  - results: necesita las predicciones de `scripts/predicciones_test.py` (slides 13 a 17).

Uso (desde la raíz del proyecto):
    python scripts/figuras_slides.py                      # todas las figuras
    python scripts/figuras_slides.py --solo eda           # solo las del análisis exploratorio
    python scripts/figuras_slides.py --preds data/predicciones --out docs/figuras
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap
from statsmodels.tsa.stattools import acf, pacf
from scipy import stats

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument('--csv', default='data/911.csv', help='dataset original (default: data/911.csv)')
parser.add_argument('--preds', default='data/predicciones', help='carpeta con test_preds.csv y sarima_resid.csv')
parser.add_argument('--out', default='docs/figuras', help='carpeta de salida de los PNG (default: docs/figuras)')
parser.add_argument('--solo', default='eda,results', help="grupos a generar: 'eda', 'results' o ambos separados por coma")
args = parser.parse_args()
csv, out, preds = args.csv, args.out, args.preds
which = set(args.solo.split(','))
os.makedirs(out, exist_ok=True)

# ---------------------------------------------------------------- estilo
INK, INK2, MUTED, GRID = '#111827', '#374151', '#6B7280', '#E5E7EB'
C = {  # color por entidad (validado: tests de daltonismo y contraste OK)
    'sarima': '#B91C1C', 'prophet': '#2F6FD0', 'lstm': '#D97706', 'sarimax': '#0F8A6B',
    'naive': '#9CA3AF', 'real': INK,
    'EMS': '#B91C1C', 'Traffic': '#1F3A5F', 'Fire': '#9CA3AF',  # mismos colores que el gráfico nativo de la slide 4
}
plt.rcParams.update({
    'font.family': 'Calibri', 'font.size': 10, 'axes.titlesize': 11, 'axes.titleweight': 'bold',
    'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
    'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.edgecolor': '#D1D5DB', 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'legend.frameon': False, 'figure.dpi': 200, 'savefig.dpi': 200, 'axes.titlelocation': 'left',
    'axes.titlepad': 6,
})
DIAS = ['Lun', 'Mar', 'Mié', 'Jue', 'Vie', 'Sáb', 'Dom']
MESES = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
MES_CORTO = {1: 'ene', 2: 'feb', 3: 'mar', 4: 'abr', 5: 'may', 6: 'jun', 7: 'jul', 8: 'ago', 9: 'sep', 10: 'oct', 11: 'nov', 12: 'dic'}


def fig(w, h, **kw):
    f = plt.figure(figsize=(w, h), **kw)
    return f


def save(f, name):
    f.savefig(os.path.join(out, name + '.png'), facecolor='white')
    plt.close(f)
    print('ok', name)


def date_axis(ax, fmt='%d/%m', interval=None):
    if interval:
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=interval))
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))


# ---------------------------------------------------------------- datos
df = pd.read_csv(csv)
df['timeStamp'] = pd.to_datetime(df['timeStamp'])
df = df.drop(columns=['e']).drop_duplicates()
df['reason'] = df['title'].str.split(':').str[0].str.strip()
h = df.set_index('timeStamp').resample('h').size().astype(float)
daily = h.resample('D').sum().iloc[1:-1]
train, test = h.iloc[:-720], h.iloc[-720:]

if 'eda' in which:
    # Slide 3: zoom 1-14 de junio de 2016 (7.15 x 2.18)
    f = fig(7.15, 2.18); ax = f.add_subplot()
    z = h['2016-06-01':'2016-06-14']
    ax.plot(z.index, z.values, color=C['Traffic'], lw=1.2)
    ax.set_ylabel('Llamadas por hora'); ax.set_xlabel('Día (junio de 2016)')
    date_axis(ax, '%d', interval=1); ax.set_ylim(0, None); ax.margins(x=0.01)
    f.tight_layout(pad=0.4); save(f, 'zoom-junio-2016')

    # Slide 4: mapa (5.10 x 4.52)
    f = fig(5.10, 4.52); ax = f.add_subplot()
    geo = df[df['lat'].between(39.8, 40.6) & df['lng'].between(-75.8, -75.0)].sample(20000, random_state=42)
    for r in ['Traffic', 'Fire', 'EMS']:
        g = geo[geo['reason'] == r]
        ax.scatter(g['lng'], g['lat'], s=1.2, alpha=0.35, color=C[r], label=r, linewidths=0, rasterized=True)
    ax.set_xlabel('Longitud (°)'); ax.set_ylabel('Latitud (°)')
    ax.set_title('Ubicación de las llamadas (muestra de 20.000)')
    leg = ax.legend(markerscale=6, loc='lower right')
    for t in leg.legend_handles: t.set_alpha(1)
    ax.set_aspect(1 / np.cos(np.radians(40.2)))
    f.tight_layout(pad=0.4); save(f, 'mapa-llamadas')

    # Slide 5: perfil por hora (7.20 x 2.94): mediana y rangos de llamadas en cada hora del día
    f = fig(7.20, 2.94); ax = f.add_subplot()
    by_hour = h.groupby(h.index.hour)
    q = by_hour.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack()
    ax.fill_between(q.index, q[0.05], q[0.95], color=C['Traffic'], alpha=0.10, lw=0, label='90 % de las horas')
    ax.fill_between(q.index, q[0.25], q[0.75], color=C['Traffic'], alpha=0.25, lw=0, label='50 % central')
    ax.plot(q.index, q[0.5], color=C['Traffic'], lw=2, marker='o', ms=3.5, label='Mediana')
    ax.set_xticks(range(0, 24, 2)); ax.set_xlim(-0.3, 23.3); ax.set_ylim(0, None)
    ax.set_xlabel('Hora del día'); ax.set_ylabel('Llamadas en la hora')
    ax.legend(loc='upper left', ncol=3)
    f.tight_layout(pad=0.4); save(f, 'llamadas-por-hora')

    # Slide 5: por día de la semana (4.55 x 1.86)
    f = fig(4.55, 1.86); ax = f.add_subplot()
    dd = daily.groupby(daily.index.day_of_week)
    med = dd.median(); q1, q3 = dd.quantile(0.25), dd.quantile(0.75)
    ax.bar(range(7), med.values, color=[C['Traffic']] * 5 + [C['naive']] * 2, width=0.62)
    ax.errorbar(range(7), med.values, yerr=[med - q1, q3 - med], fmt='none', ecolor=INK2, elinewidth=1, capsize=3)
    for i, v in enumerate(med.values):
        ax.text(i, 12, f'{v:.0f}', ha='center', va='bottom', color='white', fontsize=8, fontweight='bold')
    ax.set_xticks(range(7), DIAS); ax.set_ylabel('Llamadas por día'); ax.set_ylim(0, 480)
    ax.grid(axis='x', visible=False)
    f.tight_layout(pad=0.4); save(f, 'llamadas-por-dia')

    # Slide 5: por mes (4.55 x 1.50)
    f = fig(4.55, 1.50); ax = f.add_subplot()
    monthly = h.resample('MS').sum()
    monthly = monthly[(monthly.index >= '2016-01-01') & (monthly.index < '2020-07-01')]
    mm = (monthly / monthly.index.days_in_month).groupby(monthly.index.month).median()
    ax.bar(range(12), mm.values, color=C['Traffic'], width=0.62)
    ax.set_xticks(range(12), MESES); ax.set_ylabel('Llamadas por día'); ax.set_ylim(300, 440)
    ax.grid(axis='x', visible=False)
    f.tight_layout(pad=0.4); save(f, 'llamadas-por-mes')

    # Slide 6: mapa de calor hora x día (6.23 x 5.10), promedio de llamadas por hora
    f = fig(6.23, 5.10); ax = f.add_subplot()
    piv = h.groupby([h.index.hour, h.index.day_of_week]).mean().unstack()
    cmap = LinearSegmentedColormap.from_list('rojo', ['#FEF2F2', '#FCA5A5', '#DC2626', '#7F1D1D'])
    im = ax.imshow(piv.values, aspect='auto', cmap=cmap, origin='upper')
    ax.set_xticks(range(7), DIAS); ax.set_yticks(range(0, 24, 2), [f'{x} h' for x in range(0, 24, 2)])
    ax.set_xlabel('Día de la semana'); ax.set_ylabel('Hora del día'); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    cb = f.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label('Llamadas por hora (promedio)'); cb.outline.set_visible(False)
    ax.add_patch(plt.Rectangle((4 - 0.5, 15 - 0.5), 1, 3, fill=False, ec=INK, lw=1.5))  # viernes de 15 a 17 h
    f.tight_layout(pad=0.4); save(f, 'mapa-calor-hora-dia')

    # Slide 7: llamadas diarias por categoría, media móvil de 30 días (8.10 x 2.48)
    f = fig(8.10, 2.48); ax = f.add_subplot()
    cat = df.set_index('timeStamp').groupby('reason').resample('D').size().unstack(0).iloc[1:-1].rolling(30).mean()
    for r in ['EMS', 'Traffic', 'Fire']:
        ax.plot(cat.index, cat[r], color=C[r], lw=1.6)
        ax.text(cat.index[-1] + pd.Timedelta(days=12), cat[r].iloc[-1], r, color=INK2, va='center', fontsize=9)
    ax.set_ylabel('Llamadas por día\n(media móvil 30 días)'); ax.set_xlabel('Fecha')
    ax.set_xlim(cat.index[0], cat.index[-1] + pd.Timedelta(days=110)); ax.set_ylim(0, None)
    ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    f.tight_layout(pad=0.4); save(f, 'llamadas-por-categoria')

    # Slide 7: distribución de llamadas por hora (3.60 x 2.52)
    f = fig(3.60, 2.52); ax = f.add_subplot()
    ax.hist(h.clip(upper=60), bins=np.arange(0, 62, 2), color=C['Traffic'], edgecolor='white', linewidth=0.6)
    ax.set_xlabel('Llamadas en la hora (≥ 60 agrupadas)'); ax.set_ylabel('Cantidad de horas')
    ax.axvline(h.median(), color=C['sarima'], lw=1.5); ax.text(h.median() + 1, ax.get_ylim()[1] * 0.92, f'mediana {h.median():.0f}', color=INK2, fontsize=8.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v/1000:.0f} mil' if v else '0'))
    ax.grid(axis='x', visible=False)
    f.tight_layout(pad=0.4); save(f, 'boxplot-llamadas-hora')

    # Slide 8: ACF y PACF (7.60 x 2.66)
    f = fig(7.60, 2.66); axes = f.subplots(1, 2, sharey=True)
    lags = np.arange(73); band = 1.96 / np.sqrt(len(h))
    for ax, vals, name in [(axes[0], acf(h, nlags=72), 'ACF'), (axes[1], pacf(h, nlags=72, method='ywm'), 'PACF')]:
        ax.axhspan(-band, band, color=GRID, lw=0)
        cols = [C['sarima'] if l in (24, 48, 72) and name == 'ACF' else C['Traffic'] for l in lags[1:]]
        ax.vlines(lags[1:], 0, vals[1:], colors=cols, lw=1.4)
        ax.scatter(lags[1:], vals[1:], s=7, color=cols, zorder=3)
        ax.axhline(0, color=MUTED, lw=0.8); ax.set_xticks(range(0, 73, 12))
        ax.set_xlabel('Rezago (horas)'); ax.set_title(name); ax.set_ylim(-0.6, 0.85)
    axes[0].set_ylabel('Correlación')
    for l in (24, 48, 72):
        axes[0].annotate(f'{l} h', (l, acf(h, nlags=72)[l]), textcoords='offset points', xytext=(0, 5), ha='center', fontsize=8, color=C['sarima'])
    f.tight_layout(pad=0.4); save(f, 'acf-pacf')

    # Slide 11: partición train/test, serie diaria (10.72 x 2.60)
    # Izquierda: toda la historia. Derecha: zoom de los últimos 4 meses con las fechas de corte.
    # El 29/06 mezcla horas de entrenamiento y de prueba (el corte es a las 16 h), así que no se dibuja como punto diario.
    cut, w0 = test.index[0], train.index[-2160]
    tr_d = daily[daily.index < cut.normalize()]
    te_d = daily[daily.index > cut.normalize()]
    f = fig(10.72, 2.60); gs = f.add_gridspec(1, 2, width_ratios=[1.9, 1], wspace=0.08)
    ax, az = f.add_subplot(gs[0]), f.add_subplot(gs[1])
    for a in (ax, az):
        a.axvspan(w0, cut, color=C['sarima'], alpha=0.10, lw=0)
        a.plot(tr_d.index, tr_d.values.clip(max=650), color=C['Traffic'], lw=0.8 if a is ax else 1.2)
        a.plot(te_d.index, te_d.values, color=C['sarima'], lw=1.4)
        a.axvline(cut, color=INK, lw=1.1)
        a.set_ylim(0, 820); a.set_yticks([0, 200, 400, 600])
    # historia completa
    ax.plot([], [], color=C['Traffic'], lw=1.2, label='Entrenamiento (39.914 h)')
    ax.plot([], [], color=C['sarima'], lw=1.4, label='Prueba (720 h)')
    ax.fill_between([], [], color=C['sarima'], alpha=0.10, lw=0, label='Ventana del SARIMA (90 días)')
    ax.legend(loc='upper left', ncol=3)
    ax.set_ylabel('Llamadas por día')
    ax.set_xlabel('Fecha  ·  días con más de 650 llamadas recortados (máx.: 2.187, el 2/3/2018)')
    ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.set_xlim(daily.index[0], daily.index[-1] + pd.Timedelta(days=10))
    ax.add_patch(plt.Rectangle((mdates.date2num(pd.Timestamp('2020-03-01')), 5), 160, 800, fill=False, ec=MUTED, lw=0.8, ls='--'))
    ax.text(pd.Timestamp('2020-03-01') - pd.Timedelta(days=10), 790, 'zoom →', ha='right', va='top', fontsize=8.5, color=MUTED)
    # zoom con las fechas de corte
    az.set_xlim(pd.Timestamp('2020-03-01'), pd.Timestamp('2020-08-06'))
    az.tick_params(labelleft=False)
    az.xaxis.set_major_locator(mdates.MonthLocator())
    az.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: MES_CORTO[mdates.num2date(v).month] + '.'))
    az.set_xlabel('2020')
    az.axvline(w0, color=C['sarima'], lw=1, ls=':')
    ymark = 700
    az.annotate('', (w0, ymark), (cut, ymark), arrowprops=dict(arrowstyle='<->', color=C['sarima'], lw=1))
    az.text(w0 + (cut - w0) / 2, ymark + 20, 'entrena el SARIMA: 90 días', ha='center', va='bottom', fontsize=8.5, color=C['sarima'])
    az.annotate('', (cut, ymark), (te_d.index[-1] + pd.Timedelta(days=1), ymark), arrowprops=dict(arrowstyle='<->', color=INK, lw=1))
    az.text(cut + pd.Timedelta(days=15), ymark + 20, 'prueba:\n30 días', ha='center', va='bottom', fontsize=8.5, color=INK, linespacing=0.95)
    az.text(w0 + pd.Timedelta(days=2), 90, '31/03/2020', fontsize=8.5, color=C['sarima'], fontweight='bold')
    az.text(cut - pd.Timedelta(days=2), 90, 'Corte\n29/06/2020 16:00', ha='right', fontsize=8.5, color=INK, fontweight='bold')
    az.set_title('Últimos meses', fontsize=9.5, color=INK2)
    f.subplots_adjust(left=0.055, right=0.995, top=0.9, bottom=0.2)
    save(f, 'particion-train-test')

if 'results' in which:
    P = pd.read_csv(os.path.join(preds, 'test_preds.csv'), index_col=0, parse_dates=True)
    resid = pd.read_csv(os.path.join(preds, 'sarima_resid.csv'), index_col=0, parse_dates=True)['resid'].iloc[25:]

    # Slide E1: SARIMA vs. real, todo el test (7.75 x 2.37)
    f = fig(7.75, 2.37); ax = f.add_subplot()
    ax.fill_between(P.index, P['sarima_lo'], P['sarima_hi'], color=C['sarima'], alpha=0.12, lw=0, label='IC 95 % del SARIMA')
    ax.plot(P.index, P['real'], color=INK, lw=0.7, label='Real')
    ax.plot(P.index, P['sarima'], color=C['sarima'], lw=1.2, label='SARIMA')
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_ylabel('Llamadas por hora'); ax.set_xlabel('Fecha (2020)')
    date_axis(ax, '%d/%m', interval=3); ax.margins(x=0.005)
    ax.annotate('6/7, 15 h: 96', (pd.Timestamp('2020-07-06 15:00'), 96), xytext=(10, -4), textcoords='offset points', fontsize=8.5, color=INK2, va='top')
    ax.legend(loc='upper right', ncol=3)
    f.tight_layout(pad=0.4); save(f, 'sarima-vs-real')

    # Slide E1: primera semana completa con el ingenuo de 24 h (7.75 x 2.37)
    f = fig(7.75, 2.37); ax = f.add_subplot()
    w = P['2020-07-04':'2020-07-10 23:00']
    ax.plot(w.index, w['real'], color=INK, lw=1.0, label='Real')
    ax.plot(w.index, w['naive24'], color=C['naive'], lw=1.2, ls='--', label='Ingenuo 24 h')
    ax.plot(w.index, w['sarima'], color=C['sarima'], lw=1.4, label='SARIMA')
    ax.set_ylabel('Llamadas por hora'); ax.set_xlabel('Día (julio de 2020)')
    ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%a %d'))
    ax.set_xticks(ax.get_xticks(), [DIAS[pd.Timestamp(mdates.num2date(t)).day_of_week] + ' ' + mdates.num2date(t).strftime('%d') for t in ax.get_xticks()])
    ax.annotate('el ingenuo repite\nel pico al día siguiente', (pd.Timestamp('2020-07-07 15:00'), 96), xytext=(12, -2), textcoords='offset points', fontsize=8.5, color=MUTED, va='top')
    ax.legend(loc='upper left', ncol=3); ax.set_ylim(0, 105); ax.margins(x=0.005)
    f.tight_layout(pad=0.4); save(f, 'zoom-primera-semana')

    # Slide E1b: diagnóstico de residuos (7.30 x 4.66)
    f = fig(7.30, 4.66); axs = f.subplots(2, 2)
    a = axs[0, 0]; a.plot(resid.index, resid.values, color=C['Traffic'], lw=0.5)
    a.set_title('Residuos en el tiempo'); a.set_ylabel('Llamadas por hora'); date_axis(a, '%d/%m', interval=21)
    a.annotate('3/6/2020', (resid.idxmax(), resid.max()), xytext=(-48, -6), textcoords='offset points', fontsize=8, color=MUTED)
    a = axs[0, 1]; a.hist(resid.clip(-20, 40), bins=60, color=C['Traffic'], edgecolor='white', linewidth=0.3)
    a.set_title('Distribución'); a.set_xlabel('Residuo (llamadas por hora)'); a.set_ylabel('Cantidad de horas')
    a = axs[1, 0]; (osm, osr), (sl, ic, _) = stats.probplot(resid, dist='norm')
    a.scatter(osm, osr, s=3, color=C['Traffic'], rasterized=True); a.plot(osm, sl * osm + ic, color=C['sarima'], lw=1)
    a.set_title('Q-Q contra la normal'); a.set_xlabel('Cuantil teórico'); a.set_ylabel('Cuantil observado')
    a = axs[1, 1]; r_acf = acf(resid, nlags=170); band = 1.96 / np.sqrt(len(resid))
    a.axhspan(-band, band, color=GRID, lw=0); a.vlines(range(1, 171), 0, r_acf[1:], color=C['Traffic'], lw=0.8)
    for l in (24, 48, 168):
        a.vlines(l, 0, r_acf[l], color=C['sarima'], lw=1.6)
        a.annotate(f'{l} h', (l, r_acf[l]), xytext=(0, 4 if r_acf[l] >= 0 else -10), textcoords='offset points', ha='center', fontsize=8, color=C['sarima'])
    a.axhline(0, color=MUTED, lw=0.6); a.set_ylim(-0.08, 0.08); a.set_xticks([0, 24, 48, 72, 96, 120, 144, 168])
    a.set_title('ACF de los residuos'); a.set_xlabel('Rezago (horas)'); a.set_ylabel('Correlación')
    f.tight_layout(pad=0.4, h_pad=0.8, w_pad=1.0); save(f, 'diagnostico-residuos')

    # Slide E2 (SARIMAX): volumen relativo por día de la semana en tres períodos (7.30 x 4.66)
    def ratio(s):
        d = s.resample('D').sum(); d = d[s.resample('D').size() == 24]
        return (d.groupby(d.index.day_of_week).mean() / d.mean()).reindex(range(7))
    anom = pd.to_datetime(['2020-07-06', '2020-07-10'])
    test_clean = test[~test.index.normalize().isin(anom)]
    series = [('2019 (año normal)', ratio(h['2019']), '#1F3A5F'),
              ('Ventana del SARIMA (abr.–jun. 2020)', ratio(train.iloc[-2160:]), '#6B7280'),
              ('Prueba (jul. 2020, sin 6/7 y 10/7)', ratio(test_clean), C['sarimax'])]
    f = fig(7.30, 4.66); ax = f.add_subplot()
    x = np.arange(7); wdt = 0.26
    for i, (lab, r_, col) in enumerate(series):
        ax.bar(x + (i - 1) * wdt, r_.values, width=wdt - 0.02, color=col, label=lab)
    ax.axhline(1, color=INK2, lw=0.9, ls=':')
    ax.text(6.62, 1.005, 'promedio', fontsize=8.5, color=INK2, ha='right', va='bottom')
    ax.set_xticks(x, ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo'])
    ax.set_ylim(0.75, 1.22); ax.set_ylabel('Volumen del día ÷ promedio semanal')
    ax.set_xlabel('Día de la semana'); ax.grid(axis='x', visible=False)
    ax.legend(loc='upper right', ncol=1)
    ax.annotate('outlier del 3/6\n(miércoles)', (2, ratio(train.iloc[-2160:])[2]), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=8, color=MUTED)
    f.tight_layout(pad=0.4); save(f, 'sarimax-dia-semana')

    # Slide E3 (Prophet): perfil horario y totales por día en el test (7.30 x 4.66)
    f = fig(7.30, 4.66); a1, a2 = f.subplots(2, 1, gridspec_kw={'height_ratios': [1.1, 1]})
    prof = P.groupby(P.index.hour)[['real', 'sarima', 'prophet']].mean()
    a1.plot(prof.index, prof['real'], color=INK, lw=2, marker='o', ms=3, label='Real')
    a1.plot(prof.index, prof['sarima'], color=C['sarima'], lw=1.6, label='SARIMA')
    a1.plot(prof.index, prof['prophet'], color=C['prophet'], lw=1.6, label='Prophet')
    a1.set_xticks(range(0, 24, 2)); a1.set_xlim(-0.3, 23.3); a1.set_ylim(0, None)
    a1.set_xlabel('Hora del día'); a1.set_ylabel('Llamadas por hora\n(promedio del test)')
    a1.set_title('Ciclo diario promedio en la prueba'); a1.legend(loc='upper left', ncol=3)
    a1.annotate('Prophet hunde la madrugada', (3, prof.loc[3, 'prophet']), xytext=(16, -2), textcoords='offset points', fontsize=8.5, color=C['prophet'], va='center')
    full = P.resample('D').size() == 24
    dly = P[['real', 'sarima', 'prophet']].resample('D').sum()[full]
    dly = dly[~dly.index.isin(anom)]
    wk = dly.groupby(dly.index.day_of_week).mean()
    x = np.arange(7); wdt = 0.27
    for i, (k, lab) in enumerate([('real', 'Real'), ('sarima', 'SARIMA'), ('prophet', 'Prophet')]):
        a2.bar(x + (i - 1) * wdt, wk[k].values, width=wdt - 0.02, color=C[k], label=lab)
    a2.set_xticks(x, DIAS); a2.set_ylim(200, 400); a2.set_ylabel('Llamadas por día\n(promedio del test)')
    a2.set_xlabel('Día de la semana (sin 6/7 y 10/7)'); a2.grid(axis='x', visible=False)
    a2.set_title('Volumen por día de la semana')
    f.tight_layout(pad=0.4, h_pad=1.0); save(f, 'prophet-perfiles')

    # Slide E4 (LSTM): totales diarios en el test + perfil horario contra Prophet (7.30 x 4.66)
    f = fig(7.30, 4.66); a1, a2 = f.subplots(2, 1)
    d2 = P[['real', 'lstm', 'lstm_rolling']].resample('D').sum()[full]
    a1.plot(d2.index, d2['real'], color=INK, lw=1.8, marker='o', ms=3, label='Real')
    a1.plot(d2.index, d2['lstm'], color=C['lstm'], lw=1.6, label='LSTM a ciegas')
    a1.plot(d2.index, d2['lstm_rolling'], color=C['lstm'], lw=1.6, ls='--', label='LSTM actualizada cada 24 h')
    a1.set_ylabel('Llamadas por día'); a1.set_xlabel('Fecha (2020)'); date_axis(a1, '%d/%m', interval=3)
    a1.set_title('Total diario en la prueba'); a1.legend(loc='upper right', ncol=1); a1.set_ylim(200, 580)
    prof = P.groupby(P.index.hour)[['real', 'prophet', 'lstm']].mean()
    a2.plot(prof.index, prof['real'], color=INK, lw=2, marker='o', ms=3, label='Real')
    a2.plot(prof.index, prof['prophet'], color=C['prophet'], lw=1.6, label='Prophet')
    a2.plot(prof.index, prof['lstm'], color=C['lstm'], lw=1.6, label='LSTM a ciegas')
    a2.set_xticks(range(0, 24, 2)); a2.set_xlim(-0.3, 23.3); a2.set_ylim(0, None)
    a2.set_xlabel('Hora del día'); a2.set_ylabel('Llamadas por hora\n(promedio del test)')
    a2.set_title('Ciclo diario promedio: LSTM a ciegas ≈ Prophet'); a2.legend(loc='upper left', ncol=3)
    f.tight_layout(pad=0.4, h_pad=1.0); save(f, 'lstm-test')
