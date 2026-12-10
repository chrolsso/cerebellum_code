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


#################%%%%%%%%%%%###############
import json, numpy as np, nibabel as nib
O = "own_pipeline/social-run1/"
J = json.load(open("PATH/TO/bold_run.json"))              # <- the sidecar of this run's BOLD
keys = ["RepetitionTime","EchoTime","FlipAngle","MultibandAccelerationFactor","ParallelReductionFactorInPlane","PartialFourier","TotalReadoutTime","ReceiveCoilName","PixelBandwidth","SliceThickness","PhaseEncodingDirection","ScanningSequence","PulseSequenceName"]
print({k: J[k] for k in keys if k in J})
img = nib.load(O + "mc.nii.gz"); d = img.get_fdata(dtype=np.float32)
m = nib.load(O + "epi_mask.nii.gz").get_fdata() > 0
lab = np.rint(nib.load(O + "seg_in_epi.nii.gz").get_fdata()).astype(int)
n = d.shape[-1]; t = np.linspace(-1, 1, n)
X = np.vstack([np.ones(n), t, t**2, t**3]).T
a = d[m].T
r = a - X @ np.linalg.lstsq(X, a, rcond=None)[0]
ts = a.mean(0) / r.std(0, ddof=4)
tm = np.zeros(m.shape, np.float32); tm[m] = ts
nib.save(nib.Nifti1Image(tm, img.affine, img.header), O + "tsnr_map.nii.gz")
gm = np.isin(lab, (8, 47))[m]
print("tSNR percentiles 10/25/50/75/90, whole mask:", np.round(np.percentile(ts, [10, 25, 50, 75, 90]), 1))
print("tSNR percentiles 10/25/50/75/90, cerebellar GM:", np.round(np.percentile(ts[gm], [10, 25, 50, 75, 90]), 1))
gs = a.mean(1)
print("global signal, first 12 volumes / mean of volumes 20-60:", np.round(gs[:12] / gs[20:60].mean(), 3))
