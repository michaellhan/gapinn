import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv('data/newCI.csv')

df['rmse_est']  = (df.rmse_lower + df.rmse_upper) / 2
df['phys_est']  = (df.phys_lower + df.phys_upper) / 2

df['rmse_err_low']   = df.rmse_est - df.rmse_lower
df['rmse_err_high']  = df.rmse_upper - df.rmse_est
df['phys_err_low']   = df.phys_est - df.phys_lower
df['phys_err_high']  = df.phys_upper - df.phys_est

df = df.sort_values('phys_est')

ys     = np.arange(len(df))
labels = df.model
print(labels)

plt.rcParams.update({'font.size': 12})

fig, (ax_phys, ax_rmse) = plt.subplots(
    ncols=2, sharey=True, figsize=(14, 8),
    gridspec_kw={'width_ratios': [1, 1]}
)

ax_phys.errorbar(
    df.phys_est, ys,
    xerr=[df.phys_err_low, df.phys_err_high],
    fmt='o', capsize=5, color='tab:orange'
)
ax_phys.set_xlabel('Physics Loss')
ax_phys.set_title('Model Physics Loss with 95% CI')
ax_phys.grid(axis='x', linestyle='--', alpha=0.7)

ax_rmse.errorbar(
    df.rmse_est, ys,
    xerr=[df.rmse_err_low, df.rmse_err_high],
    fmt='o', capsize=5, color='tab:blue'
)
ax_rmse.set_xlabel('RMSE')
ax_rmse.set_title('Model RMSE with 95% CI')
ax_rmse.grid(axis='x', linestyle='--', alpha=0.7)

# Y–positions and labels only on the leftmost plot
ax_phys.set_yticks(ys)
ax_phys.set_yticklabels(labels)
ax_phys.yaxis.set_ticks_position('left')      # force ticks on left spine only

# Invert so the smallest loss is at the top
ax_phys.invert_yaxis()
# ax_rmse.invert_yaxis()  # not strictly necessary if shared

fig.tight_layout()
plt.savefig('graphs/phys_vs_rmse_CI.png', dpi=300)
plt.show()
