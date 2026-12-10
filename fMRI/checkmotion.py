import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.signal import welch
O = "own_pipeline/social-run1/"                     # <- your run folder
par = np.loadtxt(O + "mc.par")                      # 3 rotations (rad), then 3 translations (mm)
d = np.abs(np.diff(par, axis=0)); fd = np.r_[np.nan, d[:, 3:].sum(1) + 50 * d[:, :3].sum(1)]
names = ["rot_x", "rot_y", "rot_z", "trans_x", "trans_y", "trans_z"]
fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
ax[0].plot(par[:, 3:]); ax[0].legend(names[3:]); ax[0].set_ylabel("mm")
ax[1].plot(np.degrees(par[:, :3])); ax[1].legend(names[:3]); ax[1].set_ylabel("deg")
ax[2].plot(fd); ax[2].axhline(0.5, ls="--"); ax[2].set_ylabel("FD mm")
plt.savefig(O + "motion_check.png", dpi=100)
for i, k in enumerate(names):
    x = par[:, i] - par[:, i].mean(); f, p = welch(x, fs=1 / 1.5, nperseg=min(64, len(x)))
    print(k, "SD %.3f" % x.std(), "peak %.3f Hz" % f[1:][p[1:].argmax()])
