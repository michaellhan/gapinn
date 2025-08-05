import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv('data/newCI.csv')
df['rmse_est']      = (df.rmse_lower + df.rmse_upper) / 2
df['phys_est']      = (df.phys_lower + df.phys_upper) / 2
df['rmse_err_low']  = df.rmse_est   - df.rmse_lower
df['rmse_err_high'] = df.rmse_upper - df.rmse_est
df['phys_err_low']  = df.phys_est   - df.phys_lower
df['phys_err_high'] = df.phys_upper - df.phys_est

df = df.sort_values('phys_est').reset_index(drop=True)
ys = np.arange(len(df))
labels = df.model

pinn_pos = df.index[df['model'] == 'PINN'][0]
above_idx = list(range(pinn_pos - 4, pinn_pos))
below_idx = list(range(pinn_pos + 1, pinn_pos + 4))

color_above = "#42cf1b"
color_pinn  = '#1f77b4'
color_below = "#a90e0e"

colors = []
for i in range(len(df)):
    if i in above_idx:
        colors.append(color_above)
    elif i == pinn_pos:
        colors.append(color_pinn)
    elif i in below_idx:
        colors.append(color_below)
    else:
        colors.append('gray')

plt.rcParams.update({'font.size': 12})
fig, (ax_phys, ax_rmse) = plt.subplots(
    ncols=2, sharey=True, figsize=(14, 8),
    gridspec_kw={'width_ratios': [1, 1]}
)

for i, (est, low, high) in enumerate(zip(df.phys_est, df.phys_err_low, df.phys_err_high)):
    ax_phys.errorbar(
        est, ys[i],
        xerr=[[low], [high]],
        fmt='o', capsize=5,
        color=colors[i],
        ecolor=colors[i],
        markeredgecolor='black',
        markersize=8
    )
ax_phys.set_xlabel('Physics Loss')
ax_phys.set_title('Model Physics Loss with 95% CI')
ax_phys.grid(axis='x', linestyle='--', alpha=0.7)

baseline_y = ys[pinn_pos]
ax_phys.axhline(
    y=baseline_y,
    color='gray',
    linestyle='--',
    linewidth=1.5,
    alpha=0.8
)

ax_rmse.errorbar(
    df.rmse_est, ys,
    xerr=[df.rmse_err_low, df.rmse_err_high],
    fmt='o', capsize=5, color='tab:blue'
)
ax_rmse.set_xlabel('RMSE')
ax_rmse.set_title('Model RMSE with 95% CI')
ax_rmse.grid(axis='x', linestyle='--', alpha=0.7)

ax_phys.set_yticks(ys)
ax_phys.set_yticklabels(labels)
ax_phys.yaxis.set_ticks_position('left')

ax_phys.invert_yaxis()

fig.tight_layout()
plt.savefig('graphs/phys_vs_rmse_CI.png', dpi=300)
plt.show()