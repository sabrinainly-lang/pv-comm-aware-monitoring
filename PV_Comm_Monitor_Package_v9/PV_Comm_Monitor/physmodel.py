"""Physical expected-power model (revision): plane-of-array irradiance from GHI (Erbs decomposition, isotropic sky),
cell temperature (NOCT) and a linear temperature-corrected DC power model calibrated on a normal run of the plant.
Inputs that a real plant has: GHI, ambient temperature, receiver clock, site coordinates (no DNI/DHI measurement)."""
import numpy as np, pandas as pd

SITES = {'w1': ('weather/tripoli_2019.csv', 32.89, 13.18), 'w2': ('weather/sebha_2017.csv', 27.05, 14.42)}
TZ = 2.0; TILT = 20.0; AZ = 180.0; NOCT = 45.0; ALB = 0.2

def load_weather(path):
    w = pd.read_csv(path, skiprows=2)
    return w[['Month', 'Day', 'Hour', 'Minute', 'GHI', 'Temperature', 'Solar Zenith Angle', 'DNI', 'DHI']].copy()

def sun(doy, hour_local, lat, lon, shift_min=0.0):
    """Zenith and azimuth (deg, from north clockwise) at local standard time (UTC+TZ)."""
    g = 2 * np.pi / 365.0 * (doy - 1 + (hour_local - 12) / 24.0)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    dec = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g)
    tst = (hour_local * 60 + shift_min + eqt + 4 * lon - 60 * TZ) % 1440
    ha = np.radians(tst / 4 - 180); la = np.radians(lat)
    cz = np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha); cz = np.clip(cz, -1, 1)
    z = np.arccos(cz); sz = np.sin(z)
    ca = (np.sin(dec) - np.sin(la) * cz) / np.maximum(np.cos(la) * sz, 1e-6)
    az = np.degrees(np.arccos(np.clip(ca, -1, 1))); az = np.where(ha > 0, 360 - az, az)
    return np.degrees(z), az

def poa_from_ghi(ghi, doy, zen, az):
    cz = np.cos(np.radians(zen)); e0 = 1367 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365))
    kt = np.clip(ghi / np.maximum(e0 * np.maximum(cz, 0.05), 1), 0, 1.2)
    kd = np.where(kt <= .22, 1 - .09 * kt, np.where(kt <= .8, .9511 - .1604 * kt + 4.388 * kt ** 2 - 16.638 * kt ** 3 + 12.336 * kt ** 4, .165))
    dhi = kd * ghi; dni = np.where(zen < 87, np.maximum(ghi - dhi, 0) / np.maximum(cz, 0.05), 0)
    b = np.radians(TILT); cai = cz * np.cos(b) + np.sin(np.radians(zen)) * np.sin(b) * np.cos(np.radians(az - AZ))
    poa = dni * np.maximum(cai, 0) + dhi * (1 + np.cos(b)) / 2 + ghi * ALB * (1 - np.cos(b)) / 2
    return np.where(ghi > 0, poa, 0.0)

def poa_cell(df, site, shift_min=0.0):
    """df: frame with ts (Timestamp, any year), GHI, T. Returns POA (W/m2) and cell temperature (C)."""
    _, lat, lon = SITES[site]
    h = df['ts'].dt.hour + df['ts'].dt.minute / 60.0; doy = df['ts'].dt.dayofyear.values
    zen, az = sun(doy, h.values, lat, lon, shift_min)
    poa = poa_from_ghi(df['GHI'].values, doy, zen, az)
    tc = df['T'].values + (NOCT - 20) / 800.0 * poa
    return poa, tc

def calibrate(df_normal, site='w1', shift_min=0.0):
    """Least squares DC = a*POA + b*POA*(Tc-25) on a normal run (commissioning data)."""
    poa, tc = poa_from_ghi_cell = poa_cell(df_normal, site, shift_min)
    m = poa > 50; X = np.c_[poa[m] / 1000, poa[m] / 1000 * (tc[m] - 25)]
    coef, *_ = np.linalg.lstsq(X, df_normal['DC'].values[m], rcond=None)
    res = df_normal['DC'].values[m] - X @ coef
    return coef, float(np.sqrt(np.mean(res ** 2))), float(np.mean(np.abs(res) / df_normal['DC'].values[m]))

def expected_dc(df, site, coef, shift_min=0.0):
    poa, tc = poa_cell(df, site, shift_min)
    return np.maximum(coef[0] * poa / 1000 + coef[1] * poa / 1000 * (tc - 25), 0.0)

PHYS = ['r_dc', 'r_ac', 'ac_dc', 'r_dc_r6', 'r_ac_r6', 'ac_dc_r6']

def phys_features(df, site, coef, shift_min=0.0):
    """One stream per call (file order = time order). Causal window of the last 6 valid records of the same day."""
    e = np.maximum(expected_dc(df, site, coef, shift_min), 0.05)
    o = pd.DataFrame({'r_dc': df['DC'].values / e, 'r_ac': df['AC'].values / e, 'ac_dc': df['AC'].values / np.maximum(df['DC'].values, 1e-3)}, index=df.index)
    day = (df['ts'].dt.month * 100 + df['ts'].dt.day).values
    for k in ('r_dc', 'r_ac', 'ac_dc'):
        o[k + '_r6'] = o[k].groupby(day).transform(lambda s: s.rolling(6, min_periods=1).mean())
    o['hour'] = df['ts'].dt.hour + df['ts'].dt.minute / 60.0; o['decl'] = 23.45 * np.sin(2 * np.pi * (284 + df['ts'].dt.dayofyear) / 365.0)
    return o
