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


def fit_cos(alpha, A, B, g):
    return A * np.sin(2*np.pi * cfg['T_us']**2 * alpha - k * g * cfg['T_us']**2) + B


def fit_func(t, a):
    return a / np.sqrt(t)   # + b


# data loading
folder = f'delay_140ms_v1'
date, time, temp, humid, press = np.loadtxt(rf'{folder}\bme280_20261110_153401.csv', delimiter=';', unpack=True, dtype=str, skiprows=1)
temp = temp.astype(float)
humid = humid.astype(float)
press = press.astype(float)

# plot
fig = plt.figure(figsize=(8, 8), layout='constrained')
axs = fig.subplot_mosaic([['row', 'row']])

# axs['row'].plot(time, data['g+'], 'o-', ms=1, lw=0.2, c='tab:orange')
# axs['row'].plot(time, data['g-'], 'o-', ms=1, lw=0.2, c='tab:green')
axs['row'].plot(humid, 'o-', ms=0.5, lw=0.2, c='tab:blue')
# axs['row'].plot(time, aver, '--', lw=1.0, c='tab:red', label=rf'$g_m=${g_m} $m/s^2$')
# axs['row'].set_xlim([time[0], time[-1]])
axs['row'].legend(loc='upper right', fontsize=12)
axs['row'].set_xlabel(r'Time, [min]')
axs['row'].set_ylabel(r'$\Delta g$, [mGal]')
# axs['row'].set_title(f'Long Term Measurements: T = {cfg["T_us"]*1e3:.0f} ms, Fs = {fs:.1f} Hz', fontsize=14)
axs['row'].grid(which='both')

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
