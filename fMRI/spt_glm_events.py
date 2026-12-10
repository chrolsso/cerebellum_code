#!/usr/bin/env python3
import itertools, json, os, re, sys, warnings
import numpy as np, pandas as pd, nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, spearmanr
from nilearn.glm.first_level import FirstLevelModel, make_first_level_design_matrix
from nilearn.glm import threshold_stats_img
from nilearn.plotting import plot_design_matrix, plot_stat_map

# ---------------- edit these ----------------
wdir   = ""
TASKS  = ["sp-01", "sp-02"]   # run folders under own_pipeline/sub-01/
BOLDS  = ["sp-01/mc.nii.gz", "sp-02/mc_in_sp01.nii.gz"] #relative to own_pipeline/sub-01/, one space for all runs
MASK   = "mask_social.nii.gz"  # same base; for ONE run: "sp-01/epi_mask.nii.gz"
LOGS   = wdir + ""
EVENTS = [LOGS + "", LOGS + ""]  # events.tsv, one per run
PULSES = [LOGS + "", LOGS + ""] # scanner_pulses.tsv per run ("" to skip)
JSON   = wdir + "Niftis/.json"   # any run, only for the TR

MODEL  = "watch"  # watch | learn | early_late | correct | by_col
MODS     = ["acc"]  # learn: any of "trial" (time on task), "correct", "acc" (running accuracy)
ACC_WIN  = 9   # learn: trials in the running accuracy window
SPLIT    = ["prediction"] # early_late: phases split into early / mid / late thirds of each run
BY_COL   = "bad_context"  # by_col: column that splits the events
BY_PHASE = "prediction"   # by_col: which phase is split
PHASES   = ["setup", "prediction", "outcome"]   # phases that get a regressor; fixation (+ gap) = baseline
                          # add "gap" (the 1.3 s after the prediction) to model it too: cleaner baseline, more collinear

T0_AUTO      = True    # use the first scanner pulse as time zero
DROP_OVERRUN = False    # True: leave out phases flagged phase_overrun_warning
DRY_RUN      = False   # True: only build and check the designs
CONTROL      = False   # True: also refit with all onsets shifted (negative control)
CONTROL_SHIFT = 40.0   # seconds
HTML         = True  # nilearn HTML report at the end
FWHM = 4.0    # smoothing, mm
THR  = 3.1         # z threshold for counts, pictures, cluster table
# --------------------------------------------

sub  = wdir + "own_pipeline/sub-01/"
REP  = sub + "social-both/" + MODEL + "/"
BOLD_P = [sub + b for b in BOLDS]
CONF_P = [sub + t + "/confounds.tsv" for t in TASKS]
MASK_P = sub + MASK
LAB    = sub + TASKS[0] + "/seg_in_epi.nii.gz"
BG     = sub + TASKS[0] + "/mc_mean_n4.nii.gz"

if not (len(TASKS) == len(BOLDS) == len(EVENTS) == len(PULSES)):
    sys.exit("TASKS, BOLDS, EVENTS and PULSES must have the same length (one entry per run)")
for p in BOLD_P + CONF_P + EVENTS + [MASK_P, JSON]:
    if not os.path.exists(p):
        sys.exit("missing: " + p)
if any(m not in ("trial", "correct", "acc") for m in MODS):
    sys.exit('MODS may only contain "trial", "correct", "acc"')
os.makedirs(REP, exist_ok=True)

TR = json.load(open(JSON))["RepetitionTime"]
NV = [nib.load(b).shape[-1] for b in BOLD_P]
LENS = [n * TR for n in NV]
print("model: %s | runs: %s | TR %.3f s | volumes %s" % (MODEL, ",".join(TASKS), TR, NV))

# ---- time zero: the first scanner pulse -----------------------------------------
T0 = []
for i, pf in enumerate(PULSES):
    t0 = 0.0
    if pf and os.path.exists(pf):
        pl = pd.read_csv(pf, sep="\t")
        col = [c for c in pl.columns if "onset" in c.lower() or "time" in c.lower()] or [pl.columns[0]]
        t = pd.to_numeric(pl[col[0]], errors="coerce").dropna().values
        if len(t) > 2:
            if np.median(np.diff(t)) > 20:
                t = t / 1000.0
            print("run %d pulses %d (volumes %d) | first %.3f s | last %.1f s | spacing %.3f s"
                  % (i + 1, len(t), NV[i], t[0], t[-1], np.median(np.diff(t))))
            if abs(len(t) - NV[i]) > 2:
                print("   NOTE: pulse count and volume count differ; check that the log covers this run")
            if T0_AUTO:
                t0 = float(t[0])
    T0.append(t0)
    print("run %d: time zero (T0) = %.3f s" % (i + 1, t0))


# ---- events ---------------------------------------------------------------------
def prepare(path, t0, LEN, tag):
    ev = pd.read_csv(path, sep="\t")   # "n/a" becomes NaN
    for c in ("onset", "duration"):
        ev[c] = pd.to_numeric(ev[c], errors="coerce")
    ev = ev.dropna(subset=["onset"]).copy()
    ev["duration"] = ev["duration"].fillna(0.0)
    ev["trial_type"] = ev["trial_type"].astype(str).str.strip()
    if "trial_id" not in ev.columns:
        sys.exit("no trial_id column in " + path)
    if ev["onset"].max() > 5 * LEN:
        print("%s: onsets look like milliseconds, converting" % tag)
        ev["onset"] = ev["onset"] / 1000.0
        ev["duration"] = ev["duration"] / 1000.0
    ev["onset"] = ev["onset"] - t0

    def yes(c):
        if c not in ev.columns:
            return pd.Series(False, index=ev.index)
        return ev[c].astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])

    def no(c):
        if c not in ev.columns:
            return pd.Series(False, index=ev.index)
        return ev[c].astype(str).str.strip().str.lower().isin(["false", "0", "0.0"])

    bad = no("valid_for_analysis") | yes("test_only") | yes("interrupted")
    over = yes("phase_overrun_warning")
    print("%s: %d rows | not valid/test/interrupted: %d | phase overrun warnings: %d%s"
          % (tag, len(ev), int(bad.sum()), int(over.sum()), " (dropped)" if DROP_OVERRUN else " (kept)"))
    if DROP_OVERRUN:
        bad = bad | over
    ev = ev[~bad].copy()

    pr = ev[ev["trial_type"] == "prediction"].sort_values("onset").copy()
    pr["ok"] = pd.to_numeric(pr["correct"], errors="coerce") if "correct" in pr.columns else np.nan
    pr["k"] = np.arange(len(pr), dtype=float)
    pr["acc"] = pr["ok"].rolling(ACC_WIN, center=True, min_periods=3).mean()
    key = pr.dropna(subset=["trial_id"]).drop_duplicates("trial_id").set_index("trial_id")
    for c in ("ok", "k", "acc"):
        ev[c] = ev["trial_id"].map(key[c])
    ev["n_tr"] = float(len(pr))

    th = ev["k"].notna()
    third = pd.Series(np.nan, index=ev.index, dtype=object)
    third[th] = np.where(ev["k"][th] < ev["n_tr"][th] / 3.0, "early",
                         np.where(ev["k"][th] >= 2.0 * ev["n_tr"][th] / 3.0, "late", "mid"))
    ev["third"] = third

    ev["trial_type"] = ev["trial_type"].replace({"prediction_outcome_gap": "gap"})
    ev = ev[ev["trial_type"].isin(PHASES)]
    outside = (ev["onset"] < 0) | (ev["onset"] >= LEN)
    if outside.any():
        print("%s: %d modelled events fall outside the scan and are left out" % (tag, int(outside.sum())))
    ev = ev[~outside].copy()
    print("%s: phases modelled %s" % (tag, {k: int(v) for k, v in ev["trial_type"].value_counts().items()}))
    return ev, pr


evs, prs = [], []
for i, (p, t0, LEN) in enumerate(zip(EVENTS, T0, LENS)):
    e, pr = prepare(p, t0, LEN, "run %d" % (i + 1))
    evs.append(e)
    prs.append(pr)


# ---- behaviour: learning? ------------------------------------------
def behaviour(prs):
    print("\n--- behaviour in the prediction phase ---")
    rows = []
    off = 0
    for i, p in enumerate(prs):
        c = p["ok"].dropna()
        print("run %d: %d predictions, %d scored | accuracy %.2f" % (i + 1, len(p), len(c), c.mean() if len(c) else np.nan))
        rows.append(p.assign(g=np.arange(len(p)) + off, run=i + 1))
        off += len(p)
    g = pd.concat(rows)
    s = g.dropna(subset=["ok"]).reset_index(drop=True)
    if len(s) < 8:
        print("too few scored predictions for a trend")
        return
    print("overall accuracy %.2f over %d scored trials (chance is probably 0.50 with two options)" % (s["ok"].mean(), len(s)))
    s["quarter"] = pd.qcut(np.arange(len(s)), 4, labels=False) + 1
    print("accuracy by quarter of the session:")
    print(s.groupby("quarter")["ok"].agg(["mean", "count"]).round(2).to_string())
    r, pv = spearmanr(s["g"], s["ok"])
    print("correct vs trial number: rho %+.2f, p %.3f (positive = getting better)" % (r, pv))
    if "response_time" in s.columns:
        rt = pd.to_numeric(s["response_time"], errors="coerce")
        if rt.notna().sum() > 8:
            r2, p2 = spearmanr(s["g"][rt.notna()], rt.dropna())
            print("response time vs trial number: rho %+.2f, p %.3f (negative = getting faster)" % (r2, p2))
    if "response" in s.columns:
        print("answers given:", {k: int(v) for k, v in s["response"].value_counts().items()})
    print("-----------------------------------------\n")


behaviour(prs)


# ---- the models ---------------------------------------------------------------------
def clean(x):
    return re.sub(r"\W+", "_", str(x)).strip("_")


def m_watch(evs):
    return evs, {"setup": "setup", "prediction": "prediction", "outcome": "outcome",
                 "setup_minus_prediction": "setup - prediction"}


def m_learn(evs):
    out = []
    for ev in evs:
        ev = ev.assign(modulation=1.0)
        p = ev[ev["trial_type"] == "prediction"]
        extra = []
        for m in MODS:
            v = {"trial": p["k"], "correct": p["ok"], "acc": p["acc"]}[m].astype(float)
            v = v - v.mean()                               # centre inside the run
            if not np.nanstd(v.values) > 1e-9:
                sys.exit("modulator '%s' does not vary in a run (accuracy all the same?)" % m)
            extra.append(p.assign(trial_type="pred_x_" + m, modulation=v.fillna(0.0)))
        out.append(pd.concat([ev] + extra, ignore_index=True))
    con = {"prediction": "prediction"}
    for m in MODS:
        con["pred_x_" + m] = "pred_x_" + m
    print("NOTE: modulators vary WITHIN each run; a difference between the runs is absorbed by each run's own mean")
    return out, con


def m_early_late(evs):
    out = []
    for ev in evs:
        ev = ev.copy()
        for ph in SPLIT:
            m = (ev["trial_type"] == ph) & ev["third"].notna()
            ev.loc[m, "trial_type"] = [ph + "_" + x for x in ev.loc[m, "third"]]
        out.append(ev)
    con = {}
    for ph in SPLIT:
        con[ph + "_late_minus_early"] = "%s_late - %s_early" % (ph, ph)
        con[ph + "_late"] = ph + "_late"
        con[ph + "_early"] = ph + "_early"
    print("NOTE: early/late = first/last third of each run, so this is change WITHIN runs (fatigue is mixed in)")
    return out, con


def m_correct(evs):
    # both phases are split by the answer: the outcome follows the prediction at a fixed lag, so an
    # unsplit outcome would leak its right/wrong difference into the prediction contrast (and vice versa)
    out = []
    for ev in evs:
        ev = ev.copy()
        lab = np.where(ev["ok"] == 1, "right", np.where(ev["ok"] == 0, "wrong", "none"))
        for ph in ("prediction", "outcome"):
            m = (ev["trial_type"] == ph).values
            ev.loc[m, "trial_type"] = [ph + "_" + x for x in lab[m]]
        out.append(ev)
    con = {}
    for ph in ("prediction", "outcome"):
        con[ph + "_wrong_minus_right"] = "%s_wrong - %s_right" % (ph, ph)
        con[ph + "_right"] = ph + "_right"
        con[ph + "_wrong"] = ph + "_wrong"
    return out, con


def m_by_col(evs):
    for ev in evs:
        if BY_COL not in ev.columns:
            sys.exit("column %s not found; columns are: %s" % (BY_COL, list(ev.columns)))
    lev = sorted({clean(x) for ev in evs for x in ev.loc[ev["trial_type"] == BY_PHASE, BY_COL].dropna()})
    print("%s levels in the %s phase: %s" % (BY_COL, BY_PHASE, lev))
    if not 2 <= len(lev) <= 6:
        sys.exit("need between 2 and 6 levels in %s, found %d" % (BY_COL, len(lev)))
    out = []
    for ev in evs:
        ev = ev.copy()
        m = ev["trial_type"] == BY_PHASE
        ev.loc[m, "trial_type"] = [BY_PHASE + "_" + (clean(x) if pd.notna(x) else "na") for x in ev.loc[m, BY_COL]]
        out.append(ev)
    con = {}
    for a, b in itertools.combinations(lev, 2):
        con["%s_%s_minus_%s" % (BY_PHASE, a, b)] = "%s_%s - %s_%s" % (BY_PHASE, a, BY_PHASE, b)
    return out, con


MODELS = {
    "watch": m_watch,
    "learn": m_learn,
    "early_late": m_early_late,
    "correct": m_correct,
    "by_col": m_by_col,
}
if MODEL not in MODELS:
    sys.exit("MODEL must be one of: " + ", ".join(MODELS))
evs_m, CON = MODELS[MODEL](evs)

keep = ["onset", "duration", "trial_type"] + (["modulation"] if "modulation" in evs_m[0].columns else [])
evs_f = [e[keep].sort_values("onset").reset_index(drop=True) for e in evs_m]
for i, e in enumerate(evs_f):
    e.to_csv(REP + "events_used_run%d.tsv" % (i + 1), sep="\t", index=False)

print("events per regressor and run:")
print(pd.concat([e["trial_type"].value_counts().rename("run %d" % (i + 1)) for i, e in enumerate(evs_f)],
                axis=1).fillna(0).astype(int).to_string())

# ---- design check before fitting ----------------------------------------------------
dms = []
for e, n in zip(evs_f, NV):
    ft = np.linspace(0.5 * TR, (n - 1 + 0.5) * TR, n)
    dms.append(make_first_level_design_matrix(ft, e, hrf_model="spm", drift_model="cosine", high_pass=1 / 128.0))

usable = {}
for name, expr in CON.items():
    ids = set(re.findall(r"[A-Za-z_]\w*", expr))
    if all(all(i in dm.columns for i in ids) for dm in dms):
        usable[name] = expr
    else:
        print("skipped contrast %s: a regressor is missing in at least one run" % name)
if not usable:
    sys.exit("no contrast can be estimated with these events")
CON = usable

evcols = sorted(set(itertools.chain.from_iterable(e["trial_type"] for e in evs_f)))
for i, dm in enumerate(dms):
    cc = dm[[c for c in evcols if c in dm.columns]].corr()
    pairs = [(a, b, cc.loc[a, b]) for a, b in itertools.combinations(cc.columns, 2) if abs(cc.loc[a, b]) > 0.7]
    if pairs:
        print("run %d: regressors that are highly correlated (the model cannot tell them apart):" % (i + 1))
        for a, b, r in pairs:
            print("   %s ~ %s  r = %+.2f" % (a, b, r))
print("contrasts to test:", ", ".join("%s [%s]" % (k, v) for k, v in CON.items()))
if DRY_RUN:
    for i, dm in enumerate(dms):
        plot_design_matrix(dm)
        plt.savefig(REP + "design_preview_run%d.png" % (i + 1), dpi=120, bbox_inches="tight")
        plt.close("all")
    print("DRY_RUN: design pictures and events_used_run*.tsv written to", REP)
    sys.exit(0)

# ---- confounds and fit ---------------------------------------------------------------
CF = [pd.read_csv(p, sep="\t") for p in CONF_P]
MOT = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]
confs = []
for cf, n, p in zip(CF, NV, CONF_P):
    use = [c for c in MOT if c in cf.columns] + [c for c in cf.columns if c.startswith("a_comp_cor")]
    if len(cf) != n:
        sys.exit("%s has %d rows but the BOLD has %d volumes" % (p, len(cf), n))
    confs.append(cf[use].fillna(0.0))


def fit(events):
    m = FirstLevelModel(t_r=TR, hrf_model="spm", drift_model="cosine", high_pass=1 / 128.0,
                        noise_model="ar1", smoothing_fwhm=FWHM, mask_img=MASK_P, minimize_memory=False)
    m.fit(BOLD_P, events=events, confounds=confs)
    return m


print("\nfitting ...", flush=True)
model = fit(evs_f)

inmask = nib.load(MASK_P).get_fdata() > 0
lab = np.rint(nib.load(LAB).get_fdata()).astype(int) if os.path.exists(LAB) else None
if lab is not None and lab.shape != inmask.shape:
    lab = None
bg = BG if os.path.exists(BG) else None
print("voxels in the mask: %d | Bonferroni z (one-sided p<.05): %.2f" % (int(inmask.sum()), norm.isf(0.05 / inmask.sum())))


def stats(name, z):
    zd = np.nan_to_num(z.get_fdata())
    pos, neg = (zd > THR) & inmask, (zd < -THR) & inmask
    line = "%-30s max z %5.2f | min z %6.2f | z>%.1f: %6d | z<-%.1f: %6d" % (
        name, zd[inmask].max(), zd[inmask].min(), THR, int(pos.sum()), THR, int(neg.sum()))
    if lab is not None:
        gm, wm = np.isin(lab, (8, 47)), np.isin(lab, (7, 46))
        line += " | cerebellar GM +%d/-%d WM +%d/-%d" % (int((pos & gm).sum()), int((neg & gm).sum()),
                                                        int((pos & wm).sum()), int((neg & wm).sum()))
    print(line, flush=True)


print()
for name, expr in CON.items():
    z = model.compute_contrast([expr] * len(NV), output_type="z_score")      # one expression per run
    nib.save(z, REP + "z_" + name + ".nii.gz")
    stats(name, z)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            thr = threshold_stats_img(z, mask_img=MASK_P, alpha=0.05, height_control="fdr", two_sided=True)[1]
        print("   FDR q<0.05 threshold |z| = %s" % ("none survives" if not np.isfinite(thr) else "%.2f" % float(thr)))
    except Exception as exc:
        print("   FDR threshold not computed:", exc)
    for axis in ("z", "y", "x"):
        try:
            plot_stat_map(z, bg_img=bg, threshold=THR, display_mode=axis, cut_coords=7,
                          black_bg=False, title="%s  %s  |z|>%.1f" % (MODEL, name, THR))
            plt.savefig(REP + "map_%s_%s.png" % (name, axis), dpi=120, bbox_inches="tight")
        except Exception as exc:
            print("   picture %s/%s failed: %s" % (name, axis, exc))
        plt.close("all")

# ---- negative control -----------------------------------------------------------------
if CONTROL:
    print("\nnegative control: all onsets shifted +%.0f s (the positive effects should mostly disappear)" % CONTROL_SHIFT)
    st = np.sort(evs[0].loc[evs[0]["trial_type"] == "setup", "onset"].values)
    if len(st) > 2:
        print("   trials repeat every ~%.1f s. With such a regular rhythm a shifted design still partly overlaps the real"
              % np.median(np.diff(st)))
        print("   one, so look at both signs and compare with the real counts; do not expect exactly zero.")
    sh = []
    for e, LEN in zip(evs_f, LENS):
        e = e.copy()
        e["onset"] = e["onset"] + CONTROL_SHIFT
        sh.append(e[e["onset"] < LEN])
    ctl = fit(sh)
    for name, expr in CON.items():
        try:
            stats("control " + name, ctl.compute_contrast([expr] * len(NV), output_type="z_score"))
        except Exception as exc:
            print("control %s failed: %s" % (name, exc))

# ---- is it just head motion? ----------------------------------------------------------
print("\nevent regressors vs head motion (|r| above ~0.3 = the task and the head move together):")
for i, dm in enumerate(model.design_matrices_):
    cols = [c for c in dm.columns if c in evcols]
    worst, wname = 0.0, ""
    for c in cols:
        for m in MOT + ["framewise_displacement"]:
            if m not in CF[i].columns:
                continue
            v = pd.to_numeric(CF[i][m], errors="coerce").fillna(0.0).values[:len(dm)]
            if np.std(v) > 0 and np.std(dm[c].values) > 0:
                r = abs(float(np.corrcoef(dm[c].values, v)[0, 1]))
                if r > worst:
                    worst, wname = r, "%s ~ %s" % (c, m)
    print("   run %d: largest |r| = %.2f (%s) -> %s" % (i + 1, worst, wname, "fine" if worst < 0.3 else "CAUTION"))
    plot_design_matrix(dm)
    plt.savefig(REP + "design_run%d.png" % (i + 1), dpi=120, bbox_inches="tight")
    plt.close("all")

# ---- HTML -------------------------------------------------------------------------------
html = REP + "glm_report.html" if HTML else None
title = "%s  %s" % ("+".join(TASKS), MODEL)
if HTML:
    try:
        from nilearn.reporting import make_glm_report
        make_glm_report(model, contrasts=CON, bg_img=bg, threshold=THR, cluster_threshold=10, title=title).save_as_html(html)
    except Exception as exc:
        print("make_glm_report failed (%s); trying model.generate_report" % exc)
        try:
            model.generate_report(contrasts=CON, bg_img=bg, threshold=THR, cluster_threshold=10, title=title).save_as_html(html)
        except Exception as exc2:
            html = None
            print("no HTML report:", exc2)
print("\nwritten to", REP)
if html:
    print("open", html, "in a browser (or the VS Code preview)")