import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter
import allantools
from matplotlib import rcParams

# plot settings
rcParams['font.size'] = 14
plt.rcParams["font.family"] = "Century Gothic"
plt.rcParams['savefig.dpi'] = 300
rcParams["legend.frameon"] = True


def fit_cos(alpha, A, B, C, g):
    scan, corr = alpha
    return A * np.sin(2*np.pi * cfg['T_us']**2 * (scan + C * corr) - k * g * cfg['T_us']**2) + B


def fit_func(t, a):
    return a / np.sqrt(t)   # + b


# data loading
folder = f'delay_90ms_v1'
param, value = np.loadtxt(f'{folder}\config.txt', delimiter=' ', unpack=True, dtype=str)
cfg = {}
for par, val in zip(param, value):
    cfg[par] = float(val)
cfg['T_us'] = cfg['T_us'] * 1e-6
# cfg['num'] = cfg['num'] * 20
c = 299792458
k = 2 * np.pi * (cfg['omega1_thz'] + cfg['omega2_thz']) / c * 1e12
dt = 0.090 + 0.04965 + 0.004
dt = dt * 2 * cfg['num']

raw = np.loadtxt(f'{folder}\data.txt', delimiter=' ', unpack=True, dtype=str)
data = {}
start = 0
stop = 10000
for key, arr in zip(raw[:, 0], raw[:, 1:]):
    if key != 'date' and key != 'time':
        data[key] = np.array(arr[start:stop], dtype=float)
    else:
        data[key] = np.array(arr[start:stop], dtype=str)

# preprocess data
coef = 1
data['sum3+'] *= coef
data['sum3-'] *= coef
data['norm+'] = (data['sum1+'] - data['sum3+']) / (data['sum2+'] - data['sum3+'])
data['norm-'] = (data['sum1-'] - data['sum3-']) / (data['sum2-'] - data['sum3-'])

# optimize vibrational correction
window = int(cfg['num'])
length = len(data['norm+'])
cycles = length // window
a_p, a_m, da = cfg['alpha+_hz'], cfg['alpha-_hz'], 1/((cfg['num']-1)*cfg['T_us']**2)
data['coef+'] = np.zeros(cycles)
data['coef-'] = np.zeros(cycles)
data['g+'] = np.zeros(cycles)
data['g-'] = np.zeros(cycles)
data['norm+'] = data['norm+'][:int(cycles*window)].reshape((cycles, window))
data['scan+'] = data['scan+'][:int(cycles*window)].reshape((cycles, window))
data['corr+'] = data['corr+'][:int(cycles*window)].reshape((cycles, window))
data['norm-'] = data['norm-'][:int(cycles*window)].reshape((cycles, window))
data['scan-'] = data['scan-'][:int(cycles*window)].reshape((cycles, window))
data['corr-'] = data['corr-'][:int(cycles*window)].reshape((cycles, window))
data['date'] = data['date'][:int(cycles*window)].reshape((cycles, window))
data['time'] = data['time'][:int(cycles*window)].reshape((cycles, window))

for i in range(cycles):
    norm = data['norm+'][i]
    scan = data['scan+'][i]
    corr = data['corr+'][i]
    guess = [abs(np.amax(norm) - np.amin(norm)) / 2,
             np.mean(norm),
             6,
             2*np.pi*cfg['alpha+_hz']/k]
    popt, pcov = curve_fit(fit_cos, np.vstack((scan, corr)), norm, p0=guess, maxfev=10000)
    data['coef+'][i] = popt[2]
    data['g+'][i] = abs(popt[3])

    norm = data['norm-'][i]
    scan = data['scan-'][i]
    corr = data['corr-'][i]
    guess = [abs(np.amax(norm) - np.amin(norm)) / 2,
             np.mean(norm),
             -6,
             2*np.pi*cfg['alpha-_hz']/k]
    popt, pcov = curve_fit(fit_cos, np.vstack((scan, corr)), norm, p0=guess, maxfev=10000)
    data['coef-'][i] = popt[2]
    data['g-'][i] = abs(popt[3])
    print(i)

data['g'] = (data['g+'] + data['g-']) / 2

# data finalizing
data['g+'] = (data['g+'] - np.mean(data['g+'])) * 1e5
data['g-'] = (data['g-'] - np.mean(data['g-'])) * 1e5
data['g'] = (data['g'] - np.mean(data['g'])) * 1e5
low_clip, high_clip = -10.0, +10.0
data['g+'] = np.clip(data['g+'], low_clip, high_clip)
data['g-'] = np.clip(data['g-'], low_clip, high_clip)
data['g'] = np.clip(data['g'], low_clip, high_clip)

time = np.linspace(dt, dt*(len(data['g'])-1), len(data['g'])) / 60

# allan dev calculation (av_protocol)
fs = 1 / dt
taus, adev, errors, ns = allantools.oadev(data['g'], rate=fs, data_type="freq", taus='all')
popt, pcov = curve_fit(fit_func, taus[5:20], adev[5:20])
g_s = round(popt[0], 2)

print('Mean values:')
print(f'a_c+ = {np.mean(data["coef+"]):.2f},  a_c- = {np.mean(data["coef-"]):.2f}')
print('STD values:')
print(f'a_c+ = {np.std(data["coef+"]):.2f},  a_c- = {np.std(data["coef-"]):.2f}')

"""# data loading
T = 14      # ms
dt = 0.320 + 0.04965 + 0.008
dt = dt * 2
file_name = 'grav_data_T_14_delay_320_ms_v4'
date, time, gp, gm, grav = np.loadtxt(f'{file_name}.txt', delimiter=' ', unpack=True, dtype=str)
print(len(grav))
start = 0
end = -1
gp = gp[start:end:2].astype(float)
gm = gm[start:end:2].astype(float)
# grav = grav[start:end].astype(float)
grav = (gp + gm) / 2
g_m = round(np.mean(grav), 8)
gp = (gp - np.mean(gp)) * 1e5
gm = (gm - np.mean(gm)) * 1e5
grav = (grav - np.mean(grav)) * 1e5
low_clip, high_clip = -15.0, +15.0
gp = np.clip(gp, low_clip, high_clip)
gm = np.clip(gm, low_clip, high_clip)
grav = np.clip(grav, low_clip, high_clip)
time = np.linspace(dt, dt*(len(grav)-1), len(grav)) / 60

# data filtering
sg_window = 10
sg_order = 3
aver = savgol_filter(grav, sg_window, sg_order)
# grav = grav - aver

# allan dev calculation (av_protocol)
fs = 1 / dt
taus, adev, errors, ns = allantools.oadev(grav, rate=fs, data_type="freq", taus='all')
popt, pcov = curve_fit(fit_func, taus[5:], adev[5:])
g_s = round(popt[0], 2)

# fft calc
n = len(grav)
fft_data = np.abs(np.fft.fft(grav)[:n//2]) * 2/n
fft_freq = np.fft.fftfreq(n, dt)[:n//2]
fft_data = fft_data[1:]
fft_freq = fft_freq[1:]"""

# plot
fig = plt.figure(figsize=(8, 8), layout='constrained')
axs = fig.subplot_mosaic([['row', 'row'],
                          ['allan', 'fft']])

# axs['row'].plot(time, gp, 'o-', ms=1, lw=0.2, c='tab:orange')
# axs['row'].plot(time, gm, 'o-', ms=1, lw=0.2, c='tab:green')
axs['row'].plot(time, data['g'], 'o-', ms=1, lw=0.2, c='tab:blue')
# axs['row'].plot(time, aver, '--', lw=1.0, c='tab:red', label=rf'$g_m=${g_m} $m/s^2$')
axs['row'].set_xlim([time[0], time[-1]])
axs['row'].legend(loc='upper right', fontsize=12)
axs['row'].set_xlabel(r'Time, [min]')
axs['row'].set_ylabel(r'$\Delta g$, [mGal]')
axs['row'].set_title(f'Long Term Measurements: T = {cfg["T_us"]*1e3:.0f} ms, Fs = {fs:.1f} Hz', fontsize=14)
axs['row'].grid(which='both')

axs['fft'].plot(time, data['coef+'], 'o-', ms=1, lw=0.2, c='tab:red')
axs['fft'].plot(time, data['coef-'], 'o-', ms=1, lw=0.2, c='tab:blue')
# axs['fft'].set_xlim([fft_freq[0], fft_freq[-1]])
# axs['fft'].set_yscale('log')
axs['fft'].set_ylabel(r'Amplitude')
axs['fft'].set_xlabel(r'Frequency, [Hz]')
axs['fft'].grid(which='both')
# axs['fft'].set_ylim([1e-4, 1e0])
axs['fft'].set_title(f'FFT', fontsize=14)

axs['allan'].loglog(taus, adev, 'o-', c='blue', lw=1, ms=1)
axs['allan'].loglog(taus, fit_func(taus, *popt), '--', c='red', lw=1, ms=4, label=(f'{g_s} '+r'$mGal/\sqrt{Hz}$'))
axs['allan'].set_ylabel(r'$\Delta g$, [mGal]')
axs['allan'].set_xlabel(r'Time, [sec]')
axs['allan'].set_title(f'Allan Dev', fontsize=14)
axs['allan'].grid(which='both')
axs['allan'].set_ylim([1e-2, 1e1])
axs['allan'].legend(loc='upper right', fontsize=12)

plt.tight_layout()
plt.savefig(rf'{folder}\fig_allan_dev.png')
plt.show()
