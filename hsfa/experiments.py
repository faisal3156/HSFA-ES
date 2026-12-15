"""All simulation experiments of the revised HSFA-ES paper (30 independent seeds each).

python -m hsfa.experiments <name>   (names: scal density hw ablation sens attack fault proto validate all)
Results are written to results/<name>.json (one record per run).
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hsfa.sim import HW, Net, ablations, baseline_bounds, escalations, reference_events, run, schemes, Workload, draw, SIZES, OVH  # noqa
from hsfa.logic import ForwardingPolicy  # noqa

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SEEDS = list(range(1, int(os.environ.get("HSFA_SEEDS", "30")) + 1))
T = 60.0


def _clean(r):
    return {k: v for k, v in r.items() if not k.startswith("_")}


def _job(args):
    kind, sname, N, seed, kw = args
    sch = (schemes() if kind == "s" else ablations() if kind == "a" else baseline_bounds())[sname]
    if "policy" in kw:
        sch = copy.deepcopy(sch); sch.policy = kw.pop("policy")
    if "proto" in kw:
        sch = copy.deepcopy(sch); sch.proto = kw.pop("proto")
    if "stagger" in kw:
        sch = copy.deepcopy(sch); sch.stagger_batches = bool(kw.pop("stagger"))
    if "alert_local" in kw:
        sch = copy.deepcopy(sch); sch.alert_local = bool(kw.pop("alert_local"))
    if "edge_ops" in kw:
        sch = copy.deepcopy(sch); sch.edge_ops = tuple(kw.pop("edge_ops"))
    tag = kw.pop("tag", None)
    keep = kw.pop("keep_series", False)
    r = run(sch, N, seed, T=kw.pop("T", T), keep_series=keep, **kw)
    if keep:
        r = postprocess_series(r, kw)
    r = _clean(r)
    if tag is not None:
        r["tag"] = tag
    return r


def postprocess_series(r, kw):
    """Recovery time: first second after attack onset from which the attacked ward's per-second
    p95 latency stays within 10 % of its pre-attack level for 5 consecutive seconds."""
    s = r.pop("_series")
    att = kw.get("attack")
    if not att:
        return r
    w0, t0 = att.get("ward", 0), att.get("t0")
    m = s["ward"] == w0
    t, lat = s["t"][m], s["lat"][m]
    sec = np.floor(t).astype(int)
    p95 = {k: np.percentile(lat[sec == k], 95) for k in np.unique(sec)}
    base = np.median([v for k, v in p95.items() if k < t0 - 1]) if any(k < t0 - 1 for k in p95) else np.nan
    ks = sorted(k for k in p95 if k >= int(t0))
    rec = np.nan
    for i, k in enumerate(ks):
        win = ks[i:i + 5]
        if len(win) == 5 and all(p95[x] <= 1.1 * base for x in win):
            rec = k - t0
            break
    r["recovery_s"] = float(max(0.0, rec)) if not np.isnan(rec) else np.nan
    r["attacked_ward_p95_ms"] = float(np.percentile(lat[t >= t0], 95) * 1e3) if (t >= t0).any() else np.nan
    r["attacked_ward_peak_p95_ms"] = float(max(p95[k] for k in ks) * 1e3) if ks else np.nan
    r["pre_attack_p95_ms"] = float(base * 1e3)
    return r


def _job_key(args):
    """Stable identity of one run (scheme, N, seed and every parameter), used for checkpoints."""
    import hashlib
    return hashlib.sha1(repr(args).encode()).hexdigest()


def _job_idx(item):
    i, args = item
    return i, _job(args)


def pool_run(jobs, name):
    """Runs every job; if HSFA_CKPT is set, each finished run is appended to <HSFA_CKPT>/<name>.partial.jsonl
    immediately, and runs already in that file are not repeated after an interruption."""
    t = time.time()
    keys = [_job_key(copy.deepcopy(j)) for j in jobs]
    ck_dir = os.environ.get("HSFA_CKPT")
    done = {}
    ck = None
    if ck_dir:
        os.makedirs(ck_dir, exist_ok=True)
        ck = os.path.join(ck_dir, f"{name}.partial.jsonl")
        if os.path.exists(ck):
            for line in open(ck):
                try:
                    rec = json.loads(line)
                    done[rec["key"]] = rec["result"]
                except Exception:
                    pass                      # a line cut off by the interruption is simply run again
        done = {k: v for k, v in done.items() if k in set(keys)}
    todo = [(i, j) for i, j in enumerate(jobs) if keys[i] not in done]
    print(f"{name}: {len(jobs)} runs, {len(jobs) - len(todo)} restored from checkpoint, {len(todo)} to run", flush=True)
    out = [None] * len(jobs)
    for i, k in enumerate(keys):
        if k in done:
            out[i] = done[k]
    if todo:
        fh = open(ck, "a") if ck else None
        with Pool(os.cpu_count()) as p:
            for n, (i, r) in enumerate(p.imap_unordered(_job_idx, todo, chunksize=1), 1):
                out[i] = r
                if fh:
                    fh.write(json.dumps({"key": keys[i], "result": r}) + "\n"); fh.flush(); os.fsync(fh.fileno())
                if n % max(1, len(todo) // 10) == 0:
                    print(f"  {name}: {n}/{len(todo)} new runs done ({time.time() - t:.0f}s)", flush=True)
        if fh:
            fh.close()
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(os.path.join(RES, f"{name}.json"), "w"))
    print(f"{name}: {len(out)} runs in {time.time() - t:.0f}s")
    return out


# ------------------------------------------------------------------------------------------
def exp_scal():
    Ns = [250, 500, 1000, 2500, 5000, 10000]
    jobs = [("s", s, N, sd, {}) for s in schemes() for N in Ns for sd in SEEDS]
    return pool_run(jobs, "scal")


def exp_density():
    jobs = [("s", s, 8 * d, sd, {"dev_per_ward": d}) for s in schemes() for d in [25, 50, 100, 200, 400, 800] for sd in SEEDS]
    return pool_run(jobs, "density")


def exp_hw():
    jobs = []
    for s in schemes():
        for he in [1.0, 3.0, 10.0]:
            for hd in [1.0, 10.0, 50.0]:
                for sd in SEEDS:
                    jobs.append(("s", s, 2000, sd, {"hw": HW(edge=he, dev=hd), "tag": f"edge{he:g}_dev{hd:g}"}))
    return pool_run(jobs, "hw")


def exp_ablation():
    jobs = []
    for v in ablations():
        for sd in SEEDS:
            jobs.append(("a", v, 2000, sd, {"tag": "nominal"}))
            jobs.append(("a", v, 3000, sd, {"tag": "hot_constrained", "hw": HW(edge=20.0), "hot_ward_factor": 40.0}))
            jobs.append(("a", v, 1000, sd, {"tag": "smurf", "keep_series": True,
                                            "attack": dict(kind="Smurf Attack", bots=20, amp=10, t0=20.0, ward=0)}))
            jobs.append(("a", v, 1000, sd, {"tag": "wan_outage", "fault": dict(wan_outage=(20.0, 30.0))}))
    return pool_run(jobs, "ablation")


def _sens_seed(sd):
    ND = 60
    rng = np.random.default_rng(sd)
    wl = Workload(ND, 3600, 0, rng).build()   # 60 device-hours per seed
    ref = reference_events(wl, ND)
    nref = int((ref > 0).sum())
    rows = []
    for name, pol in sens_policies():
        ev, act = escalations(wl, pol, ND)
        by = {}
        for i in np.nonzero(ev > 0)[0]:
            by.setdefault(wl["dev"][i], []).append(wl["k"][i])
        got = sum(any(abs(k - wl["k"][i]) <= 5 for k in by.get(wl["dev"][i], [])) for i in np.nonzero(ref > 0)[0])
        rows.append({"seed": sd, "policy": name, "alerts_per_dev_h": float((ev > 0).sum() / ND),
                     "fwd_frac": float(act.mean()), "ref_events": nref,
                     "coverage": float(got / nref) if nref else np.nan})
    return rows


def exp_sens():
    """Clinical forwarding sensitivity (data-driven, timing independent)."""
    with Pool(os.cpu_count()) as p:
        rows = [r for part in p.map(_sens_seed, SEEDS) for r in part]
    json.dump(rows, open(os.path.join(RES, "sens.json"), "w"))
    print("sens", len(rows))
    return rows


def _ecg_record(item):
    from hsfa.calibrate import qrs_detect, stream_detect
    rec, sig, beats, detector = item
    x = np.asarray(sig[:, 0]).astype(float)
    fs, W = 360, 3600
    if detector == "pan_tompkins":       # HSFA-ES edge analytics: adaptive thresholds, streaming (causal)
        det = stream_detect(x, fs)       # 1-s windows through the per-device streaming detector
    else:                                 # earlier fixed-threshold detector, kept as an ablation
        det = []
        for i in range(0, len(x) - W + 1, W):
            det += list(qrs_detect(x[i:i + W]) + i)
        det = np.array(det)
    tol = int(0.15 * fs)
    # constant group delay of the detector, estimated per record and compensated
    near = [beats[np.argmin(np.abs(beats - d))] - d for d in det[::10]] if len(beats) and len(det) else [0]
    lag = int(np.median(near))
    det = det + lag
    matched_b = np.zeros(len(beats), bool)
    tp = 0
    j = 0
    for d in np.sort(det):
        k = np.searchsorted(beats, d)
        cand = [c for c in (k - 1, k) if 0 <= c < len(beats) and not matched_b[c] and abs(beats[c] - d) <= tol]
        if cand:
            c = min(cand, key=lambda c: abs(beats[c] - d))
            matched_b[c] = True
            tp += 1
    fn, fp = len(beats) - tp, len(det) - tp
    return {"record": rec, "detector": detector, "beats": int(len(beats)), "detected": int(len(det)), "tp": int(tp), "fn": int(fn), "fp": int(fp),
            "lag_samples": lag, "se": tp / max(1, len(beats)), "ppv": tp / max(1, len(det))}


def exp_ecg():
    """Accuracy of the edge QRS analytics against the cardiologist annotations of every MIT-BIH record."""
    from hsfa.datasets import mitbih_records
    items = [(r, np.asarray(s), b, dt) for r, (s, b) in mitbih_records().items() for dt in ("pan_tompkins", "fixed_threshold")]
    with Pool(os.cpu_count()) as p:
        rows = p.map(_ecg_record, items)
    json.dump(rows, open(os.path.join(RES, "ecg.json"), "w"))
    for dt in ("pan_tompkins", "fixed_threshold"):
        rr = [r for r in rows if r["detector"] == dt]
        tp, fn, fp = (sum(r[k] for r in rr) for k in ("tp", "fn", "fp"))
        print(f"ecg [{dt}]: {len(rr)} records, Se={tp / (tp + fn):.4f}, PPV={tp / (tp + fp):.4f}")
    return rows


def sens_policies():
    P = []
    for u in [3, 4, 5, 6, 7]:
        P.append((f"news2_u{u}", ForwardingPolicy(urgent_at=u)))
    for p in [1, 2, 3, 5, 10]:
        P.append((f"news2_p{p}", ForwardingPolicy(persistence=p)))
    P.append(("news2_nored", ForwardingPolicy(red_flag=False)))
    for h in [90, 100, 110, 120, 130]:
        P.append((f"hr_{h}", ForwardingPolicy(hr_only=True, hr_threshold=float(h), persistence=1)))
    P.append(("islam25", ForwardingPolicy(hr_only=True, hr_threshold=120.0, spo2_threshold=90.0, persistence=1)))
    return P


def exp_attack():
    jobs = []
    for kind in ["Smurf Attack", "DoS Attack", "Nmap Port Scan", "Sybil"]:
        for bots in [1, 5, 20, 50]:
            for kd, v in [("a", "HSFA-ES (full)"), ("a", "w/o guard v2"), ("a", "w/o admission ctrl"),
                          ("s", "Islam'25"), ("s", "Kaur'25"), ("s", "Ghani'25")]:
                for he in [1.0, 10.0]:
                    for sd in SEEDS:
                        att = dict(kind=kind, bots=bots, t0=20.0, ward=0, amp=10, rate=500.0)
                        jobs.append((kd, v, 500, sd, {"attack": att, "hw": HW(edge=he), "keep_series": True,
                                                       "tag": f"{kind}|{bots}|{he:g}"}))
    return pool_run(jobs, "attack")


def exp_adaptive():
    """Adaptive low-and-slow attacker that rotates its source identity every 2 frames, so that no
    single source crosses a per-source threshold; aggregate rate R from 500 to 10,000 frames/s."""
    jobs = []
    variants = [("s", "HSFA-ES"), ("a", "w/o guard v2"), ("a", "w/o admission ctrl"),
                ("s", "Islam'25"), ("s", "Kaur'25"), ("s", "Ghani'25")]
    for R in [500, 2000, 5000, 10000]:   # below ward Wi-Fi saturation (radio jamming is out of scope)
        for kind, v in variants:
            for he in [1.0, 10.0]:
                for sd in SEEDS:
                    att = dict(kind="Rotating", rate=float(R), per_src=2, t0=20.0, ward=0)
                    jobs.append((kind, v, 500, sd, {"attack": att, "hw": HW(edge=he), "keep_series": True,
                                                    "tag": f"rot|{R}|{he:g}"}))
    return pool_run(jobs, "adaptive")


# ------------------------------------------------------------------------------------------ clinical outcomes
def _news2_parts_vec(rr, spo2, sbp, hr, temp=None):
    """Vectorised NEWS2 component scores (same bands as hsfa.logic.news2_parts); missing -> 0."""
    def band(x, edges, scores):
        out = np.zeros(len(x))
        ok = ~np.isnan(x) & (x > 0)
        idx = np.searchsorted(edges, x[ok], side="left")
        out[ok] = np.asarray(scores)[idx]
        return out
    p = {"rr": band(rr, [8, 11, 20, 24], [3, 1, 0, 2, 3]),
         "spo2": band(spo2, [91, 93, 95], [3, 2, 1, 0]),
         "sbp": band(sbp, [90, 100, 110, 219], [3, 2, 1, 0, 3]),
         "hr": band(hr, [40, 50, 90, 110, 130], [3, 1, 0, 1, 2, 3])}
    if temp is not None:   # NEWS2 temperature bands: <=35.0:3, 35.1-36.0:1, 36.1-38.0:0, 38.1-39.0:1, >=39.1:2
        p["temp"] = band(temp, [35.0, 36.0, 38.0, 39.0], [3, 1, 0, 1, 2])
    return p


def _onsets(alert, pid):
    prev = np.concatenate([[False], alert[:-1]])
    first = np.concatenate([[True], pid[1:] != pid[:-1]])
    prev[first] = False
    return alert & ~prev


def _clin_metrics(alert, D, mask_pat, rng, n_boot=500):
    """Patient-level early-warning metrics on the stays selected by mask_pat (bool per patient id)."""
    pid, t, lab = D["pid"], D["ICULOS"], D["SepsisLabel"]
    sel = mask_pat[D["pidx"]]
    on = _onsets(alert, pid)
    pats = np.nonzero(mask_pat)[0]
    tsep = D["tsep"]                       # onset hour per patient index (nan = never septic)
    hit = np.zeros(len(mask_pat), bool); lead = np.full(len(mask_pat), np.nan)
    pi = D["pidx"]
    win = sel & ~np.isnan(tsep[pi]) & alert & (t >= tsep[pi] - 12) & (t <= tsep[pi])
    if win.any():
        import pandas as pd
        idx = np.nonzero(win)[0]
        fa = pd.Series(t[idx]).groupby(pi[idx]).min()
        k = fa.index.to_numpy()
        hit[k] = True
        lead[k] = tsep[k] - fa.to_numpy()
    septic = pats[~np.isnan(tsep[pats])]
    non = pats[np.isnan(tsep[pats])]
    hours = np.bincount(pi[sel], minlength=len(mask_pat)).astype(float)
    ons = np.bincount(pi[sel & on], minlength=len(mask_pat)).astype(float)
    anyal = np.bincount(pi[sel & alert], minlength=len(mask_pat)) > 0

    def stats(sp, nn):
        sens = hit[sp].mean() if len(sp) else np.nan
        burden = ons[nn].sum() / (hours[nn].sum() / 24) if hours[nn].sum() else np.nan
        spec = 1 - anyal[nn].mean() if len(nn) else np.nan
        return sens, burden, spec
    sens, burden, spec = stats(septic, non)
    bs = np.array([stats(rng.choice(septic, len(septic)), rng.choice(non, len(non))) for _ in range(n_boot)])
    lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
    return {"septic_stays": int(len(septic)), "non_septic_stays": int(len(non)),
            "sens_12h": float(sens), "sens_12h_ci": [float(lo[0]), float(hi[0])],
            "lead_h_median": float(np.nanmedian(lead[septic])) if hit[septic].any() else None,
            "alarms_per_patient_day": float(burden), "alarms_per_patient_day_ci": [float(lo[1]), float(hi[1])],
            "stays_without_alarm_non_septic": float(spec), "alert_hours_frac": float(alert[sel].mean())}


def _auroc(score, y):
    from sklearn.metrics import roc_auc_score
    ok = ~np.isnan(score)
    return float(roc_auc_score(y[ok], score[ok])) if len(np.unique(y[ok])) == 2 else None


def exp_clinical():
    """Outcome-labelled validation of the escalation rules on the PhysioNet/CinC 2019 sepsis data:
    40,336 ICU stays from two hospital systems (A, B), hourly vitals, Sepsis-3 onset labels. Rules are
    fixed a priori; the learned edge model is trained on hospital A only and tested on hospital B."""
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from hsfa.datasets import DATA
    z = np.load(os.path.join(DATA, "sepsis.npz"))
    df = pd.DataFrame({k: z[k] for k in z.files})
    VIT = ["HR", "O2Sat", "Temp", "SBP", "Resp"]
    gq = df.groupby("pid")
    for c in VIT:   # hours since the vital was last measured (before carrying values forward)
        meas_h = df["ICULOS"].where(df[c].notna())
        df[c + "_age"] = (df["ICULOS"] - meas_h.groupby(df["pid"]).ffill()).fillna(99.0).clip(upper=99.0)
    for c in VIT:
        df[c] = df.groupby("pid")[c].ffill()               # last observation carried forward (causal)
    D = {k: df[k].to_numpy() for k in df.columns}
    upid, pidx = np.unique(D["pid"], return_inverse=True)
    D["pidx"] = pidx
    lab = D["SepsisLabel"] > 0
    first = pd.Series(np.where(lab, D["ICULOS"], np.nan)).groupby(pidx).min().reindex(range(len(upid))).to_numpy()
    D["tsep"] = first + 6                                    # label starts 6 h before Sepsis-3 onset
    setp = pd.Series(D["set"]).groupby(pidx).first().to_numpy()
    P4 = _news2_parts_vec(D["Resp"], D["O2Sat"], D["SBP"], D["HR"])
    P5 = _news2_parts_vec(D["Resp"], D["O2Sat"], D["SBP"], D["HR"], D["Temp"])
    n4, n5 = sum(P4.values()), sum(P5.values())
    red4 = np.any(np.vstack(list(P4.values())) == 3, axis=0)
    red5 = np.any(np.vstack(list(P5.values())) == 3, axis=0)
    g = df.groupby("pid")
    n5s = pd.Series(n5)
    rise5 = (n5s - n5s.groupby(D["pid"]).transform(lambda x: x.rolling(7, min_periods=1).min())).to_numpy()
    hr, rr, sbp, o2, tp = D["HR"], D["Resp"], D["SBP"], D["O2Sat"], D["Temp"]
    nz = lambda x: np.nan_to_num(x, nan=-1)
    rules = {
        "HSFA-ES NEWS2 (4 vitals, as deployed)": (n4 >= 5) | red4,
        "HSFA-ES NEWS2 (5 vitals incl. temperature)": (n5 >= 5) | red5,
        "HSFA-ES NEWS2-5 + trend": (n5 >= 5) | red5 | ((n5 >= 3) & (rise5 >= 2)),
        "NEWS2 emergency only (>=7)": n5 >= 7,
        "Single HR>100": nz(hr) > 100,
        "Single HR>120": nz(hr) > 120,
        "Islam'25 (HR>120 or SpO2<90)": (nz(hr) > 120) | ((nz(o2) > 0) & (nz(o2) < 90)),
        "qSOFA vitals (RR>=22 and SBP<=100)": (nz(rr) >= 22) & (nz(sbp) > 0) & (nz(sbp) <= 100),
        "SIRS vitals (>=2 of HR>90, RR>20, T<36 or >38)": ((nz(hr) > 90).astype(int) + (nz(rr) > 20)
                                                          + ((nz(tp) > 0) & ((nz(tp) < 36) | (nz(tp) > 38)))) >= 2,
    }
    rng = np.random.default_rng(2019)
    rows = []
    for name, al in rules.items():
        for sname, m in (("A", setp == 0), ("B", setp == 1), ("A+B", np.ones(len(upid), bool))):
            rows.append({"policy": name, "set": sname, **_clin_metrics(np.asarray(al, bool), D, m, rng)})
    # learned lightweight edge model (logistic regression, 16 multiply-adds): trained on hospital A,
    # alarm threshold set on A to the time in alarm of the NEWS2 rule, evaluated on hospital B
    feats = []
    for c in ["HR", "O2Sat", "Temp", "SBP", "Resp"]:
        x = df[c].to_numpy()
        feats += [np.nan_to_num(x, nan=np.nanmedian(x)), np.nan_to_num(x - g[c].shift(6).to_numpy(), nan=0.0)]
    feats += [n5, P5["rr"], P5["spo2"], P5["sbp"], P5["hr"], P5["temp"]]
    X = np.vstack(feats).T
    mu, sd = X[D["set"] == 0].mean(0), X[D["set"] == 0].std(0) + 1e-9
    X = (X - mu) / sd
    trA = D["set"] == 0
    lr = LogisticRegression(max_iter=500, class_weight="balanced").fit(X[trA], lab[trA])
    prob = lr.predict_proba(X)[:, 1]
    target = [r for r in rows if r["policy"] == "HSFA-ES NEWS2 (5 vitals incl. temperature)" and r["set"] == "A"][0]["alert_hours_frac"]
    thr = float(np.quantile(prob[trA], 1.0 - target))     # same share of patient-hours in alarm as NEWS2 on A
    for sname, m in (("A", setp == 0), ("B", setp == 1)):
        rows.append({"policy": "HSFA-ES learned edge score (LR, trained on A)", "set": sname,
                     "threshold": float(thr), **_clin_metrics(prob >= thr, D, m, rng)})
    # ---- alarm management: NEWS2 with hysteresis (raise at urgent, stand down only when NEWS2 < 3),
    #      the escalation state kept by the edge escalator; removes on/off flapping around the threshold
    urg = ((n5 >= 5) | red5)
    hyst = np.zeros(len(urg), bool)
    pid_arr = D["pid"]
    act_ = False
    for i in range(len(urg)):
        if i == 0 or pid_arr[i] != pid_arr[i - 1]:
            act_ = False
        if urg[i]:
            act_ = True
        elif n5[i] < 3:
            act_ = False
        hyst[i] = act_
    for sname, m in (("A", setp == 0), ("B", setp == 1), ("A+B", np.ones(len(upid), bool))):
        rows.append({"policy": "HSFA-ES NEWS2-5 with alarm hysteresis", "set": sname, **_clin_metrics(hyst, D, m, rng)})

    # ---- learned edge score v2: gradient-boosted trees (100 trees of depth <= 4: a few hundred comparisons
    #      per patient-hour) on causal features; trained on hospital A only
    from sklearn.ensemble import HistGradientBoostingClassifier
    F = {}
    for c in VIT:
        x = df[c]
        F[c] = x
        F[c + "_d6"] = x - g[c].shift(6)
        r12 = x.groupby(df["pid"]).rolling(12, min_periods=1)
        F[c + "_max12"] = r12.max().reset_index(level=0, drop=True)
        F[c + "_min12"] = r12.min().reset_index(level=0, drop=True)
        F[c + "_sd12"] = r12.std().reset_index(level=0, drop=True)
        F[c + "_age"] = df[c + "_age"]
    for k, v in P5.items():
        F["news_" + k] = v
    F["news2"] = n5
    F["news2_rise6"] = rise5
    F["iculos"] = df["ICULOS"]
    for c in ("Age", "Gender"):
        if c in df.columns:
            F[c.lower()] = df[c]
    XF = pd.DataFrame(F).to_numpy(dtype=float)
    gb = HistGradientBoostingClassifier(max_iter=100, max_depth=4, learning_rate=0.1, class_weight="balanced",
                                        random_state=2019).fit(XF[trA], lab[trA])
    prob2 = gb.predict_proba(XF)[:, 1]

    def thr_for_burden(score, target):
        # threshold on hospital A whose share of patient-hours in alarm equals `target`. Matching on time in
        # alarm (not on alarm onsets) prevents a smooth score from looking quiet by holding long alarms.
        return float(np.quantile(score[trA], 1.0 - target))
    hours_A = {r["policy"]: r["alert_hours_frac"] for r in rows if r["set"] == "A"}
    thr2 = thr_for_burden(prob2, hours_A["HSFA-ES NEWS2 (5 vitals incl. temperature)"])
    for sname, m in (("A", setp == 0), ("B", setp == 1)):
        rows.append({"policy": "HSFA-ES learned edge score v2 (GBT, trained on A)", "set": sname,
                     "threshold": float(thr2), **_clin_metrics(prob2 >= thr2, D, m, rng)})
    # ---- equal-alarm-time comparison: the learned score's threshold is set on hospital A to the share of
    #      patient-hours in alarm that each comparison rule has on A; sensitivity is compared on hospital B
    for rname in ("Islam'25 (HR>120 or SpO2<90)", "Single HR>120", "qSOFA vitals (RR>=22 and SBP<=100)",
                  "Single HR>100", "SIRS vitals (>=2 of HR>90, RR>20, T<36 or >38)"):
        th = thr_for_burden(prob2, hours_A[rname])
        rows.append({"policy": f"HSFA-ES learned score at the burden of {rname}", "set": "B", "matched_to": rname,
                     "threshold": float(th), **_clin_metrics(prob2 >= th, D, setp == 1, rng)})

    auc = {}
    for sname, msk in (("A", D["set"] == 0), ("B", D["set"] == 1)):
        auc[sname] = {"NEWS2 (4 vitals)": _auroc(n4[msk].astype(float), lab[msk]),
                      "NEWS2 (5 vitals)": _auroc(n5[msk].astype(float), lab[msk]),
                      "HR": _auroc(np.nan_to_num(hr[msk], nan=np.nanmedian(hr)), lab[msk]),
                      "learned edge score": _auroc(prob[msk], lab[msk]),
                      "learned edge score v2": _auroc(prob2[msk], lab[msk])}
    # cost of the learned score on the edge: one prediction per patient-hour (single-row call, as at the edge)
    import pickle
    xs = XF[trA][:1000]
    tt = []
    for i in range(1000):
        t_ = time.perf_counter_ns(); gb.predict_proba(xs[i:i + 1]); tt.append((time.perf_counter_ns() - t_) / 1e3)
    gbt_edge = {"n_features": int(XF.shape[1]), "trees": int(gb.n_iter_), "max_depth": 4,
                "predict_us_median": float(np.median(tt)), "predict_us_p95": float(np.percentile(tt, 95)),
                "model_bytes": len(pickle.dumps(gb))}
    out = {"rows": rows, "auroc_hourly": auc, "n_rows": int(len(df)), "n_patients": int(len(upid)), "gbt_edge": gbt_edge,
           "septic": int((~np.isnan(D["tsep"])).sum()), "lr_coef": lr.coef_.ravel().round(4).tolist()}
    json.dump(out, open(os.path.join(RES, "clinical.json"), "w"), indent=1)
    for r in rows:
        if r["set"] in ("B", "A+B"):
            print(f"{r['policy'][:44]:44s} {r['set']:4s} sens12h={r['sens_12h']:.3f} alarms/pt-day={r['alarms_per_patient_day']:.2f}")
    print("AUROC", auc)
    return out


def exp_robust():
    """Seed robustness: the identical-condition comparison repeated on two further, disjoint blocks of
    seeds (1001.. and 2001..), so that conclusions do not depend on the particular seeds of the main run."""
    jobs = [("s", s, N, sd + off, {"tag": f"block{off // 1000}"}) for off in (1000, 2000)
            for s in schemes() for N in (1000, 10000) for sd in SEEDS]
    return pool_run(jobs, "robust")


def exp_bval():
    """Baseline validation: (i) most favourable no-crypto bounds of the recent schemes; (ii) the same
    seeds as the main comparison, so differences are paired."""
    jobs = [("b", b, N, sd, {"tag": "bound"}) for b in baseline_bounds() for N in (1000, 10000) for sd in SEEDS]
    return pool_run(jobs, "bval")


def exp_fault():
    jobs = []
    for s in schemes():
        for sd in SEEDS:
            jobs.append(("s", s, 1000, sd, {"tag": "wan_outage", "fault": dict(wan_outage=(20.0, 30.0))}))
            if s != "Cloud-only":
                jobs.append(("s", s, 1000, sd, {"tag": "edge_crash", "fault": dict(edge_crash=(0, 20.0))}))
    return pool_run(jobs, "fault")


def exp_proto():
    jobs = [("s", "HSFA-ES", 2000, sd, {"proto": p, "tag": p}) for p in ["mqtt", "coap", "http2"] for sd in SEEDS]
    return pool_run(jobs, "proto")


def exp_validate():
    """Simulator configured like the single-ward prototype (one edge, N devices).
    (a) service times from the isolated micro-benchmarks; (b) edge service times rescaled to the
    per-reading processing time measured inside the running prototype (separates model structure
    from calibration)."""
    from hsfa.sim import S_US
    base = float(np.mean(S_US["edge_data"]) + 0.6 * np.mean(S_US["ecg_qrs"]))
    jobs = []
    for n in [50, 100, 200]:
        # the simulator uses exactly the prototype's link emulation (50 Mb/s, 60-us frame overhead,
        # 0.5-ms propagation, no jitter, no loss), so that only processing and queueing are compared
        pnet = Net(wifi_jitter_ms=0.0, wifi_loss=0.0)
        jobs += [("s", "HSFA-ES", n, sd, {"dev_per_ward": n, "net": pnet, "tag": f"val{n}"}) for sd in SEEDS]
        pf = os.path.join(RES, f"proto_{n}.json")
        if os.path.exists(pf):
            sm = json.load(open(pf))["summary"]
            # per-reading CPU time of the edge thread (wall-clock processing time on a shared 2-vCPU host
            # also contains the intervals in which the edge is preempted by the device emulator)
            proc_us = sm.get("edge_cpu_us_mean") or sm["edge_proc_us_median"]
            f = proc_us / base
            jobs += [("s", "HSFA-ES", n, sd, {"dev_per_ward": n, "net": pnet, "hw": HW(edge=f), "tag": f"valp{n}"}) for sd in SEEDS]
    return pool_run(jobs, "validate")


def contention_factor():
    """Per-reading edge CPU time measured inside the running prototype relative to the isolated benchmark
    (largest of the 50/100/200-device runs); 1.0 if the prototype has not been run."""
    from hsfa.sim import S_US
    base = float(np.mean(S_US["edge_data"]) + 0.6 * np.mean(S_US["ecg_qrs"]))
    fs = []
    for n in [50, 100, 200]:
        pf = os.path.join(RES, f"proto_{n}.json")
        if os.path.exists(pf):
            sm = json.load(open(pf))["summary"]
            fs.append((sm.get("edge_cpu_us_mean") or sm["edge_proc_us_median"]) / base)
    return max(fs) if fs else 1.0


def exp_contended():
    """The identical-condition comparison repeated with every fog tier (T1, T2, T3) slowed by the CPU
    contention measured in the prototype, i.e. with the service times that reproduce the prototype within the
    validation error (column (b)) instead of the isolated benchmarks. Pessimistic for HSFA-ES, which does most
    of its work on the fog tiers."""
    f = contention_factor()
    jobs = [("s", s, N, sd, {"hw": HW(edge=f, t2=f, t3=f), "tag": f"contended_x{f:.2f}"})
            for s in schemes() for N in (1000, 10000) for sd in SEEDS]
    return pool_run(jobs, "contended")


def exp_sync():
    """Blacklist / revocation propagation to every edge: hierarchical (T3 signs, T2 and edges verify)
    versus cloud-mediated (cloud signs, every edge fetches over the WAN)."""
    net, hw = Net(), HW()
    rows = []
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        for W in [10, 20, 50, 100, 200]:
            n_t2 = math.ceil(W / 4)
            sign = draw(rng, "core_rev_sign", 1, hw.t3)[0]
            lanb = (SIZES["revocation_1"] + OVH["lan"]) * 8 / net.lan_bps
            # T3 -> each T2 (serialised on the T3 uplink), T2 verify, T2 -> its 4 edges, edge verify
            t2_arr = sign + net.core_prop_ms * 1e-3 + lanb * np.arange(1, n_t2 + 1)
            t2_done = t2_arr + draw(rng, "edge_rev_verify", n_t2, hw.t2)
            edge_done = []
            for g in range(n_t2):
                k = min(4, W - 4 * g)
                edge_done += list(t2_done[g] + net.lan_prop_ms * 1e-3 + lanb * np.arange(1, k + 1)
                                  + draw(rng, "edge_rev_verify", k, hw.edge))
            hier = max(edge_done)
            # cloud-mediated: cloud signs; edges poll/receive over the WAN (shared uplink, jitter)
            wan = (net.wan_prop_ms + rng.random(W) * net.wan_jitter_ms) * 1e-3
            ser = (SIZES["revocation_1"] + OVH["lan"]) * 8 / net.wan_bps * np.arange(1, W + 1)
            cloud = sign + (wan + ser + draw(rng, "edge_rev_verify", W, hw.edge)).max()
            rows.append({"seed": sd, "wards": W, "hier_ms": hier * 1e3, "cloud_ms": cloud * 1e3})
    json.dump(rows, open(os.path.join(RES, "sync.json"), "w"))
    print("sync", len(rows))


def _thr_job(args):
    sname, lam, sd, p_ev = args
    from hsfa.sim import draw_ops, sign_cost, multi_server
    sch, hw, D = schemes()[sname], HW(edge=3.0), 10.0
    rng = np.random.default_rng(1000 * sd + int(lam))
    arr = np.cumsum(rng.exponential(1.0 / lam, int(lam * D * 1.2)))
    arr = arr[arr < D]
    n = len(arr)
    svc = draw_ops(rng, sch.edge_ops, n, hw.edge)
    if not (sch.alert_fastpath and sch.sign_batch_s > 0 and sch.tiers == "three"):
        svc = svc + np.where(rng.random(n) < p_ev, sign_cost(rng, sch.alert_sign, n, hw.edge), 0.0)
    st, dp = multi_server(arr, svc, hw.edge_cores)
    lat = dp - arr
    m = arr >= 1.0                                   # 1 s warm-up
    H = D - 1.0
    busy = float(np.sum(np.clip(dp, 1.0, D) - np.clip(st, 1.0, D)))     # all work done in the window
    return dict(scheme=sname, offered_rps=lam, seed=sd,
                completed_rps=float(((dp <= D) & m).sum() / H),
                goodput_50ms_rps=float(((lat <= 0.05) & (dp <= D) & m).sum() / H),
                p95_ms=float(np.percentile(lat[m], 95) * 1e3),
                cpu_util=float(min(1.0, busy / (hw.edge_cores * H))),
                svc_us=float(svc.mean() * 1e6))


def exp_throughput():
    """Edge saturation throughput with the measured per-reading service times of each scheme on a
    Raspberry-Pi-4-class edge (3x slower than the measurement host, 2 cores). Poisson arrivals at rising
    rates; alert-signing cost added with the escalation rate observed in the nominal 2000-device run.
    Reports completed readings/s, readings/s answered within 50 ms (goodput), p95 latency and CPU use."""
    from hsfa.sim import run
    t = time.time()
    names = [s for s in schemes() if s != "Cloud-only"]
    p_ev = {}
    for s in names:
        r = run(schemes()[s], 2000, 1)
        p_ev[s] = r["n_events"] / max(1.0, r["offered_rps"] * T) if r.get("offered_rps") else 0.0
    rates = [5000, 10000, 20000, 30000, 40000, 50000, 60000, 70000, 80000, 90000, 100000, 110000, 120000]
    jobs = [(s, lam, sd, p_ev[s]) for s in names for lam in rates for sd in SEEDS[:10]]
    with Pool(os.cpu_count()) as p:
        out = p.map(_thr_job, jobs, chunksize=4)
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(os.path.join(RES, "throughput.json"), "w"))
    print(f"throughput: {len(out)} runs in {time.time() - t:.0f}s")
    return out


def exp_largescale():
    """Campus / multi-hospital scale: 10k-100k devices (50 per ward, 4 wards per T2, one T3, one shared
    100 Mb/s WAN uplink). Shows where each architecture saturates: escalation latency, share of escalations
    delivered within 1 s and 10 s, WAN load and edge CPU."""
    jobs = [("s", s, N, sd, {"T": 30.0, "tag": f"N{N}"}) for s in schemes()
            for N in [10000, 20000, 30000, 50000, 75000, 100000] for sd in SEEDS[:10]]
    return pool_run(jobs, "largescale")


EXPS = {"scal": exp_scal, "density": exp_density, "hw": exp_hw, "ablation": exp_ablation, "sens": exp_sens,
        "attack": exp_attack, "adaptive": exp_adaptive, "clinical": exp_clinical, "robust": exp_robust, "bval": exp_bval, "fault": exp_fault, "proto": exp_proto, "validate": exp_validate, "sync": exp_sync, "ecg": exp_ecg,
        "contended": exp_contended, "throughput": exp_throughput, "largescale": exp_largescale}

if __name__ == "__main__":
    names = sys.argv[1:] or ["all"]
    if names == ["all"]:
        names = list(EXPS)
    for n in names:
        EXPS[n]()
