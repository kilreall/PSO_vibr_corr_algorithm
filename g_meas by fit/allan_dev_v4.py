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


def fit_cos(alpha, A, B, g, C):
    return A * np.sin(2*np.pi * cfg['T_us']**2 * alpha - k * g * cfg['T_us']**2) + B + C * alpha


def fit_func(t, a):
    return a / np.sqrt(t)   # + b


# data loading
folder = f'cycle_120ms_v3'
param, value = np.loadtxt(f'{folder}\config.txt', delimiter=' ', unpack=True, dtype=str)
cfg = {}
for par, val in zip(param, value):
    cfg[par] = float(val)
cfg['T_us'] = cfg['T_us'] * 1e-6
# cfg['num'] += 1
c = 299792458
k = 2 * np.pi * (cfg['omega1_thz'] + cfg['omega2_thz']) / c * 1e12
dt = 0.120 #+ 0.04965 + 0.004
dt = dt * 2 * cfg['num']

raw = np.loadtxt(f'{folder}\data.txt', delimiter=' ', unpack=True, dtype=str)
data = {}
start = 1
stop = 130000
for key, arr in zip(raw[:, 0], raw[:, 1:]):
    if key != 'date' and key != 'time':
        data[key] = np.array(arr[start:stop], dtype=float)
    else:
        data[key] = np.array(arr[start:stop], dtype=str)

# preprocess data
coef = 0.00
data['sum3+'] += coef
data['sum3-'] += coef
data['norm+'] = (data['sum1+'] - data['sum3+']) / (data['sum2+'] - data['sum3+'])
data['norm-'] = (data['sum1-'] - data['sum3-']) / (data['sum2-'] - data['sum3-'])

# optimize vibrational correction
window = int(cfg['num'])
length = len(data['norm+'])
print(length)
cycles = length // window
a_c = 2
a_p, a_m, da = cfg['alpha+_hz'], cfg['alpha-_hz'], 1/((cfg['num']-1)*cfg['T_us']**2)
data['g+'] = np.zeros(cycles)
data['g-'] = np.zeros(cycles)
data['norm+'] = data['norm+'][:int(cycles*window)].reshape((cycles, window))
data['scan+'] = data['scan+'][:int(cycles*window)].reshape((cycles, window)) - cfg['alpha+_hz']
data['corr+'] = data['corr+'][:int(cycles*window)].reshape((cycles, window))
data['norm-'] = data['norm-'][:int(cycles*window)].reshape((cycles, window))
data['scan-'] = data['scan-'][:int(cycles*window)].reshape((cycles, window)) + cfg['alpha-_hz']
data['corr-'] = data['corr-'][:int(cycles*window)].reshape((cycles, window))
data['date'] = data['date'][:int(cycles*window)].reshape((cycles, window))
data['time'] = data['time'][:int(cycles*window)].reshape((cycles, window))
# data['fit_scan+'] = np.linspace(a_p - cfg['num']//2*da, a_p + cfg['num']//2*da, 10000)
# data['fit_scan-'] = np.linspace(a_m - cfg['num']//2*da, a_m + cfg['num']//2*da, 10000)

for i in range(cycles):
    norm = data['norm+'][i]
    scan = data['scan+'][i]
    corr = data['corr+'][i]
    alph = scan + a_c * corr
    guess = [abs(np.amax(norm) - np.amin(norm)) / 2,
             np.mean(norm),
             0,
             1e-6]
    popt, pcov = curve_fit(fit_cos, alph, norm, p0=guess, maxfev=10000)
    data['g+'][i] = abs(popt[2])

    norm = data['norm-'][i]
    scan = data['scan-'][i]
    corr = data['corr-'][i]
    alph = scan - a_c * corr
    guess = [abs(np.amax(norm) - np.amin(norm)) / 2,
             np.mean(norm),
             0,
             1e-6]
    popt, pcov = curve_fit(fit_cos, alph, norm, p0=guess, maxfev=10000)
    data['g-'][i] = abs(popt[2])
    print(i)

    with open(f"{folder}\grav_data_v3.txt", "a") as f:
        f.writelines(f"{data['date'][i][0]} "
                     f"{data['time'][i][0]} "
                     f"{data['g+'][i]:.8f} "
                     f"{data['g-'][i]:.8f}\n")

print(popt)
data['g'] = (data['g+'] + data['g-']) / 2

# data finalizing
g_m = np.mean(data['g'])
data['g+'] = (data['g+'] - np.mean(data['g+'])) * 1e5
data['g-'] = (data['g-'] - np.mean(data['g-'])) * 1e5
data['g'] = (data['g'] - np.mean(data['g'])) * 1e5
low_clip, high_clip = -150.0, +150.0
data['g+'] = np.clip(data['g+'], low_clip, high_clip)
data['g-'] = np.clip(data['g-'], low_clip, high_clip)
data['g'] = np.clip(data['g'], low_clip, high_clip)

time = np.linspace(dt, dt*(len(data['g'])-1), len(data['g'])) / 60
print(f'Mean g = {g_m*1e9:.0f} uGal, STD g = {np.std(data["g"])*1e3:.0f} uGal')

# allan dev calculation (av_protocol)
fs = 1 / dt
taus, adev, errors, ns = allantools.oadev(data['g'], rate=fs, data_type="freq", taus='all')
popt, pcov = curve_fit(fit_func, taus[:20], adev[:20])
g_s = round(popt[0], 2)

# plot
fig = plt.figure(figsize=(8, 8), layout='constrained')
axs = fig.subplot_mosaic([['row', 'row'],
                          ['allan', 'fft']])

# axs['row'].plot(time, data['g+'], 'o-', ms=1, lw=0.2, c='tab:orange')
# axs['row'].plot(time, data['g-'], 'o-', ms=1, lw=0.2, c='tab:green')
axs['row'].plot(time, data['g'], 'o-', ms=1, lw=0.2, c='tab:blue')
# axs['row'].plot(time, aver, '--', lw=1.0, c='tab:red', label=rf'$g_m=${g_m} $m/s^2$')
axs['row'].set_xlim([time[0], time[-1]])
axs['row'].legend(loc='upper right', fontsize=12)
axs['row'].set_xlabel(r'Time, [min]')
axs['row'].set_ylabel(r'$\Delta g$, [mGal]')
axs['row'].set_title(f'Long Term Measurements: T = {cfg["T_us"]*1e3:.0f} ms, Fs = {fs:.1f} Hz', fontsize=14)
axs['row'].grid(which='both')

"""axs['fft'].plot(fft_freq, fft_data, lw=0.2, c='tab:red')
axs['fft'].set_xlim([fft_freq[0], fft_freq[-1]])
axs['fft'].set_yscale('log')
axs['fft'].set_ylabel(r'Amplitude')
axs['fft'].set_xlabel(r'Frequency, [Hz]')
axs['fft'].grid(which='both')
axs['fft'].set_ylim([1e-4, 1e0])
axs['fft'].set_title(f'FFT', fontsize=14)"""

axs['allan'].loglog(taus, adev, 'o-', c='blue', lw=1, ms=1)
axs['allan'].loglog(taus, fit_func(taus, *popt), '--', c='red', lw=1, ms=4, label=(f'{g_s} '+r'$mGal/\sqrt{Hz}$'))
axs['allan'].set_ylabel(r'$\Delta g$, [mGal]')
axs['allan'].set_xlabel(r'Time, [sec]')
axs['allan'].set_title(f'Allan Dev', fontsize=14)
axs['allan'].grid(which='both')
axs['allan'].set_ylim([1e-2, 1e1])
axs['allan'].legend(loc='upper right', fontsize=12)

plt.tight_layout()
plt.savefig(rf'{folder}\fig_allan_dev_v3.png')
plt.show()
