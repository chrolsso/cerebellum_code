def m_by_stim(evs):
    a, b = clean(STIM_A.lower()), clean(STIM_B.lower())
    out = []
    for ev in evs:
        ev = ev.copy()
        if "stim_file" not in ev.columns:
            sys.exit("column stim_file not found; columns are: %s" % list(ev.columns))
        s = ev["stim_file"].astype(str).str.lower()
        if STIM_FROM:
            src = ev[ev["trial_type"] == STIM_FROM].drop_duplicates("trial_id").set_index("trial_id")["stim_file"].astype(str).str.lower()
            s = ev["trial_id"].map(src).fillna("")
        lab = np.where(s.str.contains(STIM_A.lower(), regex=False), a,
                       np.where(s.str.contains(STIM_B.lower(), regex=False), b, "other"))
        m = ev["trial_type"].isin(STIM_PHASES)
        ev.loc[m, "trial_type"] = [t + "_" + l for t, l in zip(ev.loc[m, "trial_type"], lab[m.values])]
        out.append(ev)
    print("events per regressor and run:")
    for i, ev in enumerate(out):
        print("  run %d: %s" % (i + 1, {k: int(v) for k, v in ev["trial_type"].value_counts().items() if k.split("_")[0] in STIM_PHASES}))
    for ph in STIM_PHASES:
        for i, ev in enumerate(out):
            for x in (a, b):
                if not (ev["trial_type"] == ph + "_" + x).any():
                    sys.exit("run %d has no %s events with '%s' in the file name" % (i + 1, ph, x))
    con = {}
    for ph in STIM_PHASES:
        con["%s_%s_minus_%s" % (ph, a, b)] = "%s_%s - %s_%s" % (ph, a, ph, b)
    return out, con
