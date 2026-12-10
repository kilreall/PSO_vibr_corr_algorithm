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
rcParams["legend.frameon"] = False


def fit_cos(alpha, A, B, g):
    return A * np.sin(2*np.pi * cfg['T_us']**2 * alpha - k * g * cfg['T_us']**2) + B


def fit_func(t, a):
    return a / np.sqrt(t)   # + b


# data loading
folder = f'cycle_120ms_v1'
param, value = np.loadtxt(f'{folder}\config.txt', delimiter=' ', unpack=True, dtype=str)
cfg = {}
for par, val in zip(param, value):
    cfg[par] = float(val)
cfg['T_us'] = cfg['T_us'] * 1e-6
cfg['num'] += 1
c = 299792458
k = 2 * np.pi * (cfg['omega1_thz'] + cfg['omega2_thz']) / c * 1e12
dt = 0.120
dt = dt * 2

raw = np.loadtxt(f'{folder}\data.txt', delimiter=' ', unpack=True, dtype=str)
data = {}
n = 2
start = 10000   # int((n - 1) * cfg['num'])
stop = -150000    # int(n * cfg['num'])
for key, arr in zip(raw[:, 0], raw[:, 1:]):
    if key != 'date' and key != 'time':
        data[key] = np.array(arr[start:stop], dtype=float)
    else:
        data[key] = np.array(arr[start:stop], dtype=str)

a_c = 6
data['vibr+'] = (data['scan+'] + a_c * data['corr+'])
data['vibr-'] = (data['scan-'] - a_c * data['corr-'])
data['norm+'] = (data['sum1+'] - data['sum3+']) / (data['sum2+'] - data['sum3+'])
data['norm-'] = (data['sum1-'] - data['sum3-']) / (data['sum2-'] - data['sum3-'])
s_rad = 2*np.pi*5*data['corr+']*cfg['T_us']**2
P_mGal = 1 / (k * cfg['T_us']**2) * 1e5
s_mGal = P_mGal * s_rad
print(np.std(s_rad))
print(np.std(s_mGal))
time = np.linspace(dt, dt*(len(s_mGal)-1), len(s_mGal)) / 60 / 60
print(np.sqrt(0.12) / (k*0.012**2*0.3*np.sqrt(1e6)))

# allan dev calculation (av_protocol)
fs = 1 / dt
taus, adev, errors, ns = allantools.oadev(s_mGal, rate=fs, data_type="freq", taus='octave')
popt, pcov = curve_fit(fit_func, taus[:], adev[:])
g_s = round(popt[0], 2)

# sum2_aver = savgol_filter(data['sum2+'], 21, 3)

# plot
fig = plt.figure(figsize=(7, 6), layout='constrained')
axs = fig.subplot_mosaic([['grav'],
                          ['adev']])

axs['grav'].plot(time, s_mGal, '-', ms=0.5, lw=0.2, c='tab:blue')
axs['grav'].scatter(0, 0, s=0.01, label='(a)')
axs['grav'].legend(loc='upper right', fontsize=12)
# axs['sum1+'].set_ylabel(r'$\Delta g$, [mGal]')
axs['grav'].grid(which='both')
axs['grav'].set_xlim([time[0], time[-1]])
axs['grav'].legend(loc='upper right', fontsize=14)
axs['grav'].set_xlabel(r'Time, [hours]')
axs['grav'].set_ylabel(r'$\Delta g_{vibr}$, [mGal]')
axs['grav'].set_title(rf'T = {cfg["T_us"]*1e3:.0f} ms, Fs = {fs*2:.1f} Hz, $\sigma_g$ = {g_s}' + r' $mGal/\sqrt{Hz}$', fontsize=14)

axs['adev'].scatter(0, 0, s=0.01, label='(b)')
axs['adev'].loglog(taus, adev, 'o-', c='blue', lw=1.0, ms=1.0)
axs['adev'].loglog(taus, fit_func(taus, *popt), '--', c='red', lw=1, ms=4)      # , label=(f'{g_s} '+r'$mGal/\sqrt{Hz}$')
# axs['sum2+'].plot(data['sum2+'], '-', ms=0.5, lw=0.5, c='tab:blue')
axs['adev'].legend(loc='upper right', fontsize=14)
# axs['sum2+'].set_ylabel(r'$\Delta g$, [mGal]')
axs['adev'].grid(which='both')
axs['adev'].set_ylabel(r'Allan Dev $\Delta g_{vibr}$, [mGal]')
axs['adev'].set_xlabel(r'Time, [sec]')

"""axs['fft'].plot(fft_freq, fft_data, lw=0.2, c='tab:red')
axs['fft'].set_xlim([fft_freq[0], fft_freq[-1]])
axs['fft'].set_yscale('log')
axs['fft'].set_ylabel(r'Amplitude')
axs['fft'].set_xlabel(r'Frequency, [Hz]')
axs['fft'].grid(which='both')
axs['fft'].set_ylim([1e-4, 1e0])
axs['fft'].set_title(f'FFT', fontsize=14)"""

"""axs['allan'].loglog(taus, adev, 'o-', c='blue', lw=1, ms=1)
axs['allan'].loglog(taus, fit_func(taus, *popt), '--', c='red', lw=1, ms=4, label=(f'{g_s} '+r'$mGal/\sqrt{Hz}$'))
axs['allan'].set_ylabel(r'$\Delta g$, [mGal]')
axs['allan'].set_xlabel(r'Time, [sec]')
axs['allan'].set_title(f'Allan Dev', fontsize=14)
axs['allan'].grid(which='both')
axs['allan'].set_ylim([1e-2, 1e1])
axs['allan'].legend(loc='upper right', fontsize=12)"""

plt.tight_layout()
plt.savefig(rf'{folder}\fig_viewer.png')
plt.show()
