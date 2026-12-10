import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from openpyxl.utils.units import points_to_pixels
from scipy.optimize import curve_fit
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter
import allantools
from matplotlib import rcParams
from datetime import datetime

# plot settings
rcParams['font.size'] = 14
plt.rcParams["font.family"] = "Century Gothic"
plt.rcParams['savefig.dpi'] = 300
rcParams["legend.frameon"] = True


def unpack_raw(raw, ready):
    for key, arr in zip(raw[:, 0], raw[:, 1:]):
        if key in ready.keys():
            if key != 'date' and key != 'time':
                ready[key] = np.array(arr, dtype=float)
            else:
                ready[key] = np.array(arr, dtype=str)
    return ready


def fit_func(t, a):
    return a / np.sqrt(t)   # + b


# 1. data loading (grav, temp, tilt)____________________________________________________________________________________
grav = {'date': np.array([]),
        'time': np.array([]),
        'date_time': np.array([]),
        'sec': np.array([]),
        'g+': np.array([]),
        'g-': np.array([]),
        'g': np.array([])}
grav_fmt = "%Y-%m-%d %H:%M:%S.%f"
grav_raw = np.loadtxt(f'grav_data_v3.txt', delimiter=' ', unpack=True, dtype=str)
grav = unpack_raw(grav_raw, grav)

temp = {'date': np.array([]),
        'time': np.array([]),
        'date_time': np.array([]),
        'sec': np.array([]),
        'temp': np.array([])}
temp_fmt = "%Y-%m-%dT%H:%M:%S.%f"
temp_raw = np.loadtxt(f'temp_data.txt', delimiter=' ', unpack=True, dtype=str)
temp = unpack_raw(temp_raw, temp)

tilt = {'date': np.array([]),
        'time': np.array([]),
        'date_time': np.array([]),
        'sec': np.array([]),
        'angle_x': np.array([]),
        'angle_y': np.array([])}
tilt_fmt = "%Y-%m-%d %H:%M:%S.%f"
tilt_raw = np.loadtxt(f'tilt_data.txt', delimiter=' ', unpack=True, dtype=str)
tilt = unpack_raw(tilt_raw, tilt)

tide = {'date': np.array([]),
        'time': np.array([]),
        'data': np.array([])}
tide_fmt = "%Y %m %d %H %M %S"
tide_raw = np.loadtxt(f'tide_data.tsf', delimiter='\t', unpack=True, dtype=str)
for i in range(len(tide_raw)):
    tide['date'] = np.append(tide['date'], tide_raw[i][:10])
    tide['time'] = np.append(tide['time'], tide_raw[i][12:20])
    tide['data'] = np.append(tide['data'], float(tide_raw[i][41:60]) * 1e-4)

# 2. process data (grav, temp, tilt)____________________________________________________________________________________
grav['g'] = (grav['g+'] + grav['g-']) / 2
grav['g'] = (grav['g'] - np.mean(grav['g'])) * 1e5
grav['date_time'] = np.zeros(len(grav['date']), dtype=datetime)
grav['sec'] = np.zeros(len(grav['date']))
for i in range(len(grav['date_time'])):
    grav['date_time'][i] = datetime.strptime(f"{grav['date'][i]} {grav['time'][i]}", grav_fmt)
    grav['sec'][i] = (grav['date_time'][i] - grav['date_time'][0]).total_seconds() / 3600

temp['date_time'] = np.zeros(len(temp['date']), dtype=datetime)
temp['sec'] = np.zeros(len(temp['date']))
for i in range(len(temp['date_time'])):
    temp['date_time'][i] = datetime.strptime(f"{temp['date'][i]}", temp_fmt)
    temp['sec'][i] = (temp['date_time'][i] - grav['date_time'][0]).total_seconds() / 3600

tilt['date_time'] = np.zeros(len(tilt['date']), dtype=datetime)
tilt['sec'] = np.zeros(len(tilt['date']))
for i in range(len(tilt['date_time'])):
    tilt['date_time'][i] = datetime.strptime(f"{tilt['date'][i]} {tilt['time'][i]}", tilt_fmt)
    tilt['sec'][i] = (tilt['date_time'][i] - grav['date_time'][0]).total_seconds() / 3600

tide['date_time'] = np.zeros(len(tide['date']), dtype=datetime)
tide['sec'] = np.zeros(len(tide['date']))
for i in range(len(tide['date_time'])):
    tide['date_time'][i] = datetime.strptime(f"{tide['date'][i]} {tide['time'][i]}", tide_fmt)
    tide['sec'][i] = (tide['date_time'][i] - grav['date_time'][0]).total_seconds() / 3600

# 3. delete outliers____________________________________________________________________________________________________
grav_base = median_filter(grav['g'], size=21, mode='nearest')
grav_diff = grav['g'] - grav_base
grav_mad = np.median(np.abs(grav_diff - np.median(grav_diff)))
grav_idx = np.flatnonzero(np.abs(grav_diff) > 5 * grav_mad)
grav_sec = np.delete(grav['sec'], grav_idx)
grav['g'] = np.delete(grav['g'], grav_idx)
grav['g'] = np.interp(grav['sec'], grav_sec, grav['g'])
print(f"Grav Outliers Num: {len(grav_idx)}")

tilt_base = median_filter(tilt['angle_x'], size=21, mode='nearest')
tilt_diff = tilt['angle_x'] - tilt_base
tilt_mad = np.median(np.abs(tilt_diff - np.median(tilt_diff)))
tilt_idx = np.flatnonzero(np.abs(tilt_diff) > 100)      #  * tilt_mad
tilt['sec'] = np.delete(tilt['sec'], tilt_idx)
tilt['angle_x'] = np.delete(tilt['angle_x'], tilt_idx)
tilt['angle_y'] = np.delete(tilt['angle_y'], tilt_idx)
print(f"Tilt Outliers Num: {len(tilt_idx)}")

nan_idx = np.argwhere(np.isnan(tilt['angle_x']))
tilt['sec'] = np.delete(tilt['sec'], nan_idx)
tilt['angle_x'] = np.delete(tilt['angle_x'], nan_idx)
tilt['angle_y'] = np.delete(tilt['angle_y'], nan_idx)
print(f"Tilt Nan Num: {len(tilt_idx)}")

# 4. data interpolation_________________________________________________________________________________________________
tilt['angle_x'] = np.interp(grav['sec'], tilt['sec'], tilt['angle_x'])
tilt['angle_y'] = np.interp(grav['sec'], tilt['sec'], tilt['angle_y'])

temp['temp'] = np.interp(grav['sec'], temp['sec'], temp['temp'])

tide['data'] = np.interp(grav['sec'], tide['sec'], tide['data'])

# 5. process data_______________________________________________________________________________________________________
sg_window = 1000
sg_order = 2
grav['aver'] = savgol_filter(grav['g'], sg_window, sg_order)

temp['shift'] = (temp['temp'] - np.mean(temp['temp'])) * -2.8

zero_x = 480
zero_y = 70
coef = 4.848e-6
tilt['shift'] = -9.81 * (((tilt['angle_x'] - zero_x) * coef)**2 + ((tilt['angle_y'] - zero_y) * coef)**2) / 2
tilt['shift'] = tilt['shift'] * 1e5

grav_corr = grav['g'] - tilt['shift'] #- temp['shift']# - tide['data']
grav_corr = grav_corr - np.mean(grav_corr)
grav['corr'] = savgol_filter(grav_corr, sg_window, sg_order)

points = 500
cycles = len(grav_corr) // points
corr_aver = grav_corr[:int(cycles * points)].reshape((cycles, points)).mean(axis=1)
corr_time = grav['sec'][:int(cycles * points):points]
print(np.std(corr_aver))

tide['data'] += -60e-3

# 6. allan deviation calculation________________________________________________________________________________________
dt = 0.130 * 42
fs = 1 / dt
taus, adev, errors, ns = allantools.adev(grav_corr, rate=fs, data_type="freq", taus='all')
popt, pcov = curve_fit(fit_func, taus[:5], adev[:5])
g_s = round(popt[0], 2)

# plot data_____________________________________________________________________________________________________________
fig = plt.figure(figsize=(6, 4), layout='constrained')
axs = fig.subplot_mosaic([['allan', 'allan'],
                          ['allan', 'allan'],
                          ['allan', 'allan']])

"""axs['grav'].scatter(grav['sec'][0], tilt['shift'][0], s=0.01, label='(a)')
# axs['grav'].plot(grav['sec'], grav['g'], 'o-', ms=0.2, lw=0.2, c='tab:blue')
# axs['grav'].plot(grav['sec'], grav['aver'], 'o', ms=0.2, lw=0.2, c='tab:blue')
# axs['grav'].plot(grav['sec'], grav['corr'], 'o-', ms=0.2, lw=0.5, c='tab:red')
axs['grav'].plot(grav['sec'], tilt['shift'], '-', ms=1, lw=1.0, c='tab:blue')
axs['grav'].set_xlim([grav['sec'][0], grav['sec'][-1]])
axs['grav'].legend(loc='upper right', fontsize=12)
axs['grav'].set_ylabel(r'$\delta g_\theta$, [mGal]')
axs['grav'].grid(which='both')

axs['tilt'].scatter(grav['sec'][0], tilt['angle_x'][0], s=0.01, label='(b)')
axs['tilt'].plot(grav['sec'], tilt['angle_x'], '-', ms=1, lw=1.0, c='tab:blue')
# axs['tilt'].plot(grav['sec'], tilt['angle_y'], '-', ms=1, lw=1.0, c='tab:red')
# axs['tilt'].plot(grav['sec'], tilt['shift'], '-', ms=1, lw=1.0, c='tab:blue')
axs['tilt'].set_xlim([grav['sec'][0], grav['sec'][-1]])
axs['tilt'].legend(loc='upper right', fontsize=12)
axs['tilt'].set_ylabel(r'$\theta_x$, [arcsec]')
axs['tilt'].grid(which='both')

axs['tide'].scatter(grav['sec'][0], tilt['angle_y'][0], s=0.01, label='(c)')
axs['tide'].plot(grav['sec'], tilt['angle_y'], '-', ms=1, lw=1.0, c='tab:red')
# axs['tide'].plot(grav['sec'], temp['shift'], '-', ms=1, lw=1.0, c='tab:blue')
# axs['tide'].plot(corr_time, corr_aver, '-', ms=1, lw=1.0, c='tab:blue')
# axs['tide'].plot(grav['sec'], tide['data'], '-', ms=1, lw=1.0, c='tab:red')
axs['tide'].set_xlim([grav['sec'][0], grav['sec'][-1]])
axs['tide'].legend(loc='upper right', fontsize=12)
axs['tide'].set_xlabel(r'Time, [hours]')
axs['tide'].set_ylabel(r'$\theta_y$, [arcsec]')
axs['tide'].grid(which='both')"""

# axs['allan'].scatter(0, 0, s=0.01, label='(d)')
axs['allan'].loglog([1e-0, 1e5], fit_func([1e-0, 1e5], *popt), '--', c='red', lw=1, ms=4, label=(f'{g_s} '+r'$mGal/\sqrt{Hz}$'))       # (f'{g_s} '+r'$mGal/\sqrt{Hz}$')
axs['allan'].loglog(taus[:-2000], adev[:-2000], 'o-', c='blue', lw=1, ms=1)
axs['allan'].set_ylabel(r'$\Delta g$, [mGal]')
axs['allan'].set_xlabel(r'Time, [sec]')
axs['allan'].set_title(r'Allan Deviation', fontsize=14)
axs['allan'].grid(which='both')
axs['allan'].set_xlim([1e-0, 1e4])
axs['allan'].set_ylim([1e-2, 1e0])
axs['allan'].legend(loc='upper right', fontsize=12)

plt.tight_layout()
plt.savefig(rf'fig_shift_compensation_v2.png')
plt.show()
