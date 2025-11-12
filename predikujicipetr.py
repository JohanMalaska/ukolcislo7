"""
python -m venv venv && source venv/bin/activate   # nebo venv\Scripts\activate na Windows
pip install --upgrade pip
pip install pandas numpy scipy matplotlib seaborn statsmodels meteostat xlsxwriter openpyxl reportlab PyPDF2 tqdm

"""
import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from meteostat import Stations, Daily, Hourly, Point
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from statsmodels.tsa.arima.model import ARIMA
from scipy.stats import norm
from tqdm import trange

# ========== Konfigurace ==========
OUTPUT_DIR = "output_brno"
os.makedirs(OUTPUT_DIR, exist_ok=True)
EXCEL_PATH = os.path.join(OUTPUT_DIR, "brno_climate_results.xlsx")
PDF_PATH = os.path.join(OUTPUT_DIR, "brno_climate_report.pdf")

# Vámi požadované horizonty (v letech)
HORIZONS = [10, 100, 1000]

# Monte Carlo parametry
N_ENSEMBLE = 1000  # počet simulací pro nejistotu
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ========== 1) Načtení historických dat (meteostat) ==========
# Použijeme přibližnou geografickou polohu Brna (střed města) nebo nejbližší stanici.
# Alternativně nahraďte ID stanice s oficiální stanicí ČHMÚ (Brno-Tuřany).
brno_point = Point(49.1951, 16.6068, 230)  # lat, lon, elevation(m)

# najdeme nejbližší stanici
stations = Stations()
stations = stations.nearby(49.1951, 16.6068)
station = stations.fetch(1)
print("Vybraná stanice:", station)

# stáhnout denní data od roku 1950 do dnes (upravit dle dostupnosti)
start = datetime(1950, 1, 1)
end = datetime.now()
st_id = station.index[0]

daily = Daily(st_id, start, end)
daily = daily.fetch()
# meteostat jmenuje sloupce tavg, tmin, tmax, prcp, wdir, wspd, etc.

# Zkusíme vybrat proměnné: denní prům. teplota (tavg), srážky (prcp), rychlost větru (wspd)
df = daily[['tavg', 'prcp', 'wspd']].copy()

# Pokud tavg není k dispozici, vytvořme průměr z tmin/tmax
if 'tavg' not in df.columns or df['tavg'].isna().all():
    if 'tmin' in daily.columns and 'tmax' in daily.columns:
        df['tavg'] = (daily['tmin'] + daily['tmax']) / 2

# Převod jednotek pokud potřeba (meteostat default °C, mm, m/s) - necháme tak
# Fill/Missing handling: jednoduchá interpolace krátkodobých mezer, delší necháme NaN
df['tavg'] = df['tavg'].interpolate(limit=7)
df['prcp'] = df['prcp'].fillna(0)  # srážky: chybějící -> 0 může být riskantní, komentovat v reportu
df['wspd'] = df['wspd'].interpolate(limit=7)

# Agregace: měsíční a roční
monthly = df.resample('M').agg({'tavg': 'mean', 'prcp': 'sum', 'wspd': 'mean'})
annual = df.resample('Y').agg({'tavg': 'mean', 'prcp': 'sum', 'wspd': 'mean'})

# Uložit surová data do Excelu
with pd.ExcelWriter(EXCEL_PATH, engine='xlsxwriter') as writer:
    df.to_excel(writer, sheet_name='daily')
    monthly.to_excel(writer, sheet_name='monthly')
    annual.to_excel(writer, sheet_name='annual')

# ========== 2) Trend estimation (lineární trend + AR residual) ==========
def fit_linear_trend(series):
    """Vrátí slope a intercept (per year) pro časovou řadu s roční frekvencí indexu (DatetimeIndex)"""
    s = series.dropna()
    years = (s.index.year + (s.index.dayofyear - 1) / 365.25).values
    A = np.vstack([years, np.ones(len(years))]).T
    slope, intercept = np.linalg.lstsq(A, s.values, rcond=None)[0]
    return slope, intercept

# vypočítat lineární trend roční průměrné teploty
t_slope, t_intercept = fit_linear_trend(annual['tavg'])
p_slope, p_intercept = fit_linear_trend(annual['prcp'])
w_slope, w_intercept = fit_linear_trend(annual['wspd'])

print("Trendy (rok): tavg_slope, prcp_slope, wspd_slope =", t_slope, p_slope, w_slope)

# Residuals (odečteme trend) pro modelování variability
years = (annual.index.year + (annual.index.dayofyear - 1) / 365.25).values
t_trend_line = t_intercept + t_slope * years
t_resid = annual['tavg'] - t_trend_line

p_trend_line = p_intercept + p_slope * years
p_resid = annual['prcp'] - p_trend_line

w_trend_line = w_intercept + w_slope * years
w_resid = annual['wspd'] - w_trend_line

# ========== 3) Stochastic model: fit AR(1) for residuals (pokud vhodné) ==========
from statsmodels.tsa.stattools import adfuller

def fit_ar1(resid_series):
    s = resid_series.dropna()
    if len(s) < 10:
        return None  # nedostatek dat
    model = ARIMA(s, order=(1,0,0)).fit()
    return model

t_ar = fit_ar1(t_resid)
p_ar = fit_ar1(p_resid)
w_ar = fit_ar1(w_resid)

# ========== 4) Simulace scénářů (trend + stochastic) ==========
def simulate_ensemble(slope, intercept, resid_model, resid_series, years_horizon, n_ens=N_ENSEMBLE):
    last_year = annual.index.year[-1]
    years = np.arange(last_year+1, last_year+years_horizon+1)
    n_years = len(years)
    sims = np.zeros((n_years, n_ens))
    resid_vals = resid_series.dropna().values
    resid_std = np.std(resid_vals, ddof=1) if len(resid_vals)>1 else 0.0

    for e in range(n_ens):
        if resid_model is not None:
            phi = resid_model.params.get('ar.L1', 0.0) if 'ar.L1' in resid_model.params else resid_model.params[1]
            sigma = np.sqrt(getattr(resid_model, "sigma2", getattr(resid_model, "scale", 0)))  # ← OPRAVA
            r = np.zeros(n_years)
            prev = resid_vals[-1] if len(resid_vals) > 0 else 0.0
            for i in range(n_years):
                eps = np.random.normal(scale=sigma)
                r[i] = phi * prev + eps
                prev = r[i]
        else:
            r = np.random.choice(resid_vals, size=n_years, replace=True)

        trend = intercept + slope * (years)
        sims[:, e] = trend + r

    sims_df = pd.DataFrame(sims, index=years)
    return sims_df

# Simulace pro teplotu, srážky, vítr
sim_t = simulate_ensemble(t_slope, t_intercept, t_ar, t_resid, max(HORIZONS))
sim_p = simulate_ensemble(p_slope, p_intercept, p_ar, p_resid, max(HORIZONS))
sim_w = simulate_ensemble(w_slope, w_intercept, w_ar, w_resid, max(HORIZONS))

# Vyber výsledků pro jednotlivé horizonty a ulož do excelu
with pd.ExcelWriter(EXCEL_PATH, engine='openpyxl', mode='a') as writer:
    for h in HORIZONS:
        sim_t.iloc[:h].to_excel(writer, sheet_name=f'temp_sim_{h}y')
        sim_p.iloc[:h].to_excel(writer, sheet_name=f'prcp_sim_{h}y')
        sim_w.iloc[:h].to_excel(writer, sheet_name=f'wind_sim_{h}y')

# ========== 5) Grafy a PDF report ==========

def plot_ensemble_years(sims_df, historic_annual, varname, unit, title):
    years = sims_df.index
    median = sims_df.median(axis=1)
    q05 = sims_df.quantile(0.05, axis=1)
    q95 = sims_df.quantile(0.95, axis=1)

    fig, ax = plt.subplots(figsize=(8,4))
    ax.plot(historic_annual.index.year, historic_annual.values, label='historie', marker='o', linewidth=1)
    ax.plot(years, median, label='sim median', linestyle='-')
    ax.fill_between(years, q05, q95, alpha=0.3, label='5–95 % interval')
    ax.set_title(title)
    ax.set_xlabel('Rok')
    ax.set_ylabel(f"{varname} ({unit})")
    ax.legend()
    ax.grid(True)
    return fig


with PdfPages(PDF_PATH) as pdf:
    # === Titulní stránka ===
    plt.figure(figsize=(8,11))
    plt.text(0.1, 0.9, "Brno – Klimatické scénáře", fontsize=20)
    plt.text(0.1, 0.85, f"Generováno: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    plt.text(0.1, 0.78, f"Stanice: {st_id}")
    plt.text(0.1, 0.7, "Metodika: lineární trend + AR(1)/bootstrap reziduí, Monte Carlo ensemble")
    plt.axis('off')
    pdf.savefig()
    plt.close()

    # === Grafy pro jednotlivé horizonty ===
    for horizon in HORIZONS:
        # Teplota
        fig_t = plot_ensemble_years(
            sim_t.iloc[:horizon],
            annual['tavg'],
            'Teplota', '°C',
            f'Roční průměrná teplota – scénář {horizon} let'
        )
        pdf.savefig(fig_t)
        plt.close(fig_t)

        # Vítr
        fig_w = plot_ensemble_years(
            sim_w.iloc[:horizon],
            annual['wspd'],
            'Rychlost větru', 'm/s',
            f'Roční průměrná rychlost větru – scénář {horizon} let'
        )
        pdf.savefig(fig_w)
        plt.close(fig_w)

        # (Volitelné – přidej i srážky)
        # fig_p = plot_ensemble_years(
        #     sim_p.iloc[:horizon],
        #     annual['prcp'],
        #     'Srážky', 'mm/rok',
        #     f'Roční úhrn srážek – scénář {horizon} let'
        # )
        # pdf.savefig(fig_p)
        # plt.close(fig_p)

    # === Stránka s interpretací a omezeními ===
    plt.figure(figsize=(8,11))
    txt = []
    txt.append("Interpretace a omezení:")
    txt.append("- Model kombinuje lineární trend (odhadnutý z historických ročních průměrů) a stochastickou komponentu (AR(1) nebo bootstrap z reziduí).")
    txt.append("- 10leté scénáře: relativně užitečné pro plánování, pokud je trend robustní a variabilita stacionární.")
    txt.append("- 100leté scénáře: orientační; vhodné porovnávat s projekcemi CMIP6/SSP.")
    txt.append("- 1000leté extrapolace: pouze ilustrativní, fyzikálně nereálné (nepředstavují reálnou predikci).")
    txt.append("- Omezení: kvalita dat, homogenizace, urban heat island, změny v měření, neznámé zpětné vazby klimatu.")
    plt.text(0.05, 0.95, "\n".join(txt), fontsize=10, va='top')
    plt.axis('off')
    pdf.savefig()
    plt.close()

print("✅ Hotovo. Výstupy v:")
print("Excel:", EXCEL_PATH)
print("PDF:", PDF_PATH)