"""Summary of the HSFA-ES results (classical-crypto version): key tables (CSV + Markdown), figures, and
improvement percentages of HSFA-ES over each comparator. Every number is read from results/*.json and
data/calib.json produced by the notebook; nothing is typed in by hand.

usage: python scripts/summarize.py <out_dir>
"""
import json
import os
import sys
import collections

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
DATA = os.environ.get("HSFA_DATA", os.path.join(HERE, "data"))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "summary")
os.makedirs(OUT, exist_ok=True)

SCH = ["HSFA-ES", "Ghani'25", "Kaur'25", "Islam'25", "Two-tier", "Flat fog", "Cloud-only"]
COMP = ["Ghani'25", "Kaur'25", "Islam'25"]
COL = {"HSFA-ES": "#1f4e9c", "Ghani'25": "#d9822b", "Kaur'25": "#b03a2e", "Islam'25": "#7d3c98",
       "Two-tier": "#2e8b57", "Flat fog": "#7f8c8d", "Cloud-only": "#34495e"}
MRK = {"HSFA-ES": "o", "Ghani'25": "s", "Kaur'25": "^", "Islam'25": "v", "Two-tier": "D", "Flat fog": "x", "Cloud-only": "*"}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.grid": True, "grid.alpha": 0.3,
                     "legend.fontsize": 6.5, "figure.dpi": 150})


def load(n):
    p = os.path.join(RES, f"{n}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def ms(a):
    a = np.asarray([x for x in a if x is not None and not (isinstance(x, float) and np.isnan(x))], float)
    if len(a) == 0:
        return np.nan, np.nan
    return float(a.mean()), float(1.96 * a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0


def fmt(m, c, d=2):
    return "-" if np.isnan(m) else f"{m:.{d}f} ± {c:.{d}f}"


def save(df, name, title):
    df.to_csv(os.path.join(OUT, name + ".csv"), index=False)
    with open(os.path.join(OUT, name + ".md"), "w") as f:
        f.write(f"### {title}\n\n" + df.to_markdown(index=False) + "\n")
    print(f"\n=== {title} ===")
    print(df.to_string(index=False))


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


HEAD = {}          # headline numbers (written to summary.json)
sc = load("scal") or []
thr = load("throughput") or []

# ---------------------------------------------------------------- capacity from the saturation test
cap = {}
if thr:
    g = collections.defaultdict(list)
    for r in thr:
        g[(r["scheme"], r["offered_rps"])].append(r)
    for (s, lam), v in g.items():
        gp = np.mean([x["goodput_50ms_rps"] for x in v])
        if gp >= 0.99 * lam:                      # sustained: >= 99 % of the offered readings within 50 ms
            cap[s] = max(cap.get(s, 0), lam)
    svc = {s: np.mean([x["svc_us"] for x in thr if x["scheme"] == s]) for s in {x["scheme"] for x in thr}}
    HEAD["edge_capacity_rps"] = cap
    HEAD["edge_service_us"] = svc

# ---------------------------------------------------------------- Table A: main comparison
METRICS = [("escalation_ms", "Escalation latency (ms)", 2), ("escalation_p95_ms", "Escalation p95 (ms)", 2),
           ("proc_latency_ms", "Processing latency (ms)", 3), ("proc_latency_p95_ms", "Processing p95 (ms)", 3),
           ("throughput_rps", "Delivered readings/s", 0), ("edge_cpu_util", "Edge CPU utilisation", 4),
           ("energy_fog_J", "Fog/cloud CPU energy (J/min)", 1), ("energy_dev_mJ_per_dev_s", "Device energy (mJ/dev·s)", 3),
           ("wan_kbps", "WAN (kb/s)", 1), ("events_missed", "Missed escalations", 1), ("esc_within_1s", "Escalations ≤1 s", 3)]
rows = []
MEAN = {}
for N in (1000, 10000):
    for s in SCH:
        v = [r for r in sc if r["scheme"] == s and r["N"] == N]
        if not v:
            continue
        row = {"N": N, "Scheme": s}
        for k, lab, d in METRICS:
            m, c = ms([r.get(k) for r in v])
            MEAN[(N, s, k)] = m
            row[lab] = fmt(m, c, d)
        row["Edge capacity (readings/s, ≤50 ms)"] = f"{cap[s]:,}" if s in cap else "-"
        rows.append(row)
if rows:
    save(pd.DataFrame(rows), "tab_main_comparison", "Main comparison, identical conditions (mean ± 95% CI, 30 seeds)")

# ---------------------------------------------------------------- improvement of HSFA-ES over each comparator
LOWER = {"escalation_ms", "escalation_p95_ms", "proc_latency_ms", "proc_latency_p95_ms", "edge_cpu_util", "energy_fog_J",
         "energy_dev_mJ_per_dev_s", "wan_kbps"}
imp = []
for N in (1000, 10000):
    for c in COMP + ["Two-tier", "Flat fog", "Cloud-only"]:
        row = {"N": N, "vs": c}
        for k, lab, _ in METRICS:
            if k not in LOWER:
                continue
            h, b = MEAN.get((N, "HSFA-ES", k), np.nan), MEAN.get((N, c, k), np.nan)
            if np.isnan(h) or np.isnan(b) or b == 0:
                row[lab] = "-"
            else:
                red = 100 * (1 - h / b)
                row[lab] = f"{red:+.1f}%" + (f" ({b / h:.1f}x)" if h > 0 and b / h >= 2 else "")
        if c in cap and "HSFA-ES" in cap:
            row["Edge capacity"] = f"{cap['HSFA-ES'] / cap[c]:.2f}x"
        imp.append(row)
if imp:
    save(pd.DataFrame(imp), "tab_improvement", "Reduction achieved by HSFA-ES (positive = HSFA-ES lower/better)")
    HEAD["improvement"] = imp

# ---------------------------------------------------------------- Table B: cryptographic cost (this machine)
cb_path = os.path.join(DATA, "calib.json")
if os.path.exists(cb_path):
    CB = json.load(open(cb_path))
    su, sz = CB["summary_us"], CB["sizes_B"]
    ops = [("DHKEM(X25519) keygen", "dhkem_keygen"), ("DHKEM(X25519) encaps", "dhkem_encaps"),
           ("DHKEM(X25519) decaps", "dhkem_decaps"), ("Ed25519 sign", "ed25519_sign"), ("Ed25519 verify", "ed25519_verify"),
           ("Device seal + attest (HSFA-ES)", "dev_seal_attest"), ("Edge per-reading (HSFA-ES)", "edge_data"),
           ("Fog-to-fog handshake (both sides)", "f2f_handshake_total"),
           ("RSA-2048 sign (Kaur'25)", "rsa_sign"), ("RSA-2048 verify (Kaur'25)", "rsa_verify"),
           ("RSA-2048 decrypt (Islam'25)", "rsa_decrypt"), ("OC-SVM inference (Islam'25)", "ocsvm_infer"),
           ("ECDH P-224 (Ghani'25)", "ecdh_p224"), ("PBKDF2 100k (Ghani'25)", "pbkdf2_100k"),
           ("AES-CFB + HMAC seal (Ghani'25)", "cfb_hmac_seal"), ("AES-CFB + HMAC open (Ghani'25)", "cfb_hmac_open"),
           ("ECDSA P-256 sign", "ecdsa_sign"), ("ECDSA P-256 verify", "ecdsa_verify")]
    rows = [{"Operation": lab, "Median (µs)": f"{su[k]['median']:.2f}", "p95 (µs)": f"{su[k]['p95']:.2f}"}
            for lab, k in ops if k in su]
    save(pd.DataFrame(rows), "tab_crypto", f"Measured cost per operation ({CB.get('host', {}).get('cpu', 'this machine')})")
    HEAD["sizes_B"] = sz

# ---------------------------------------------------------------- Table C: security results (real implementation)
A = load("attacks")
if A:
    rows = []
    def add(name, att, ok, note=""):
        rows.append({"Attack / test": name, "Attempts": att, "Result": ok, "Note": note})
    for k in ("replay_within_window", "replay_after_window", "in_transit_alteration", "header_tampering",
              "impersonation_admission", "forged_data_frames", "rogue_edge", "mitm_channel", "insider_forged_alarm"):
        if k in A:
            v = A[k]
            att = v.get("attempts", v.get("frames", v.get("trials", "")))
            rej = v.get("rejected", v.get("detected", v.get("blocked", "")))
            add(k.replace("_", " "), att, f"{rej} rejected/detected" if rej != "" else json.dumps({kk: vv for kk, vv in v.items() if not isinstance(vv, (dict, list))})[:80])
    F = A.get("f2f_authentication", {})
    if F:
        tot = sum(v["attempts"] for k, v in F.items() if isinstance(v, dict) and "rejected" in v)
        rej = sum(v["rejected"] for k, v in F.items() if isinstance(v, dict) and "rejected" in v)
        add("fog-to-fog handshake attacks (14 types)", tot, f"{rej} rejected",
            f"honest {F['valid_sessions']['established']}/{F['valid_sessions']['attempts']}; FS keys recovered {F['forward_secrecy_after_key_leak']['session_keys_recovered']}")
    I = A.get("identity_binding", {})
    if I:
        b = I["bqr_strong"]
        add("BQR: randomised adversaries (victim never quarantined)", b["trials"], f"{b['violations_quarantine_or_revoke']} violations",
            f"{b['adversarial_frames']:,} frames; victim {b['victim_readings_accepted']}/{b['victim_readings']} accepted")
        b = I["bqr_strong_epochs"]
        add("BQR across epoch roll-over", b.get("trials", ""), f"{b['violations_quarantine_or_revoke']} violations")
        fr = I["admission_front_run"]
        add("admission front-running", fr["trials"], f"{fr['copy_rejected']} rejected")
        for k, v in I["mac_clone"].items():
            add(f"MAC cloning {k}", v.get("frames", ""), "victim kept" if not v["quarantined_or_revoked"] else "VICTIM BLOCKED",
                f"genuine {v['genuine_accepted']}/{v['genuine_sent']}")
    CE = A.get("compromised_edge", {})
    for k in ("drop_one_hide", "fabricate_hide"):
        if k in CE:
            v = CE[k]
            add(f"compromised edge: {k}", v.get("suppressed_escalations", v.get("fabrications", "")),
                f"{v.get('suppressions_detected', v.get('fabrications_detected', ''))} detected by T3")
    if "post_compromise_healing" in A:
        add("post-compromise healing", "", json.dumps({kk: vv for kk, vv in A["post_compromise_healing"].items() if not isinstance(vv, (dict, list))})[:90])
    save(pd.DataFrame(rows), "tab_security", "Attacks on the real implementation")

# ---------------------------------------------------------------- Table D: DoS / adaptive attacker vs comparators
def att_table(d, tagf, label):
    rows = []
    g = collections.defaultdict(list)
    for r in d:
        g[(r["scheme"], r["tag"])].append(r)
    for (s, t), v in sorted(g.items()):
        if not tagf(t):
            continue
        p, pc = ms([r.get("attacked_ward_p95_ms") for r in v])
        b, _ = ms([r.get("pre_attack_p95_ms") for r in v])
        rc, rcc = ms([r.get("recovery_s") for r in v])
        cpu, _ = ms([r.get("edge_cpu_util") for r in v])
        rows.append({"Attack": t, "Scheme": s, "Pre-attack p95 (ms)": fmt(b, 0, 2).split(" ±")[0],
                     "Under-attack p95 (ms)": fmt(p, pc, 2), "Recovery (s)": fmt(rc, rcc, 1), "Edge CPU": f"{cpu:.3f}"})
    return rows
rows = []
at = load("attack")
if at:
    rows += att_table(at, lambda t: t.endswith("|50|10"), "attack")
ad = load("adaptive")
if ad:
    rows += att_table(ad, lambda t: t.startswith("rot|") and t.endswith("|10"), "adaptive")
if rows:
    save(pd.DataFrame(rows), "tab_attack_load", "Ward under attack (50 bots or rotating attacker, slow edge 10x)")

# ---------------------------------------------------------------- Table E: ablation
ab = load("ablation")
if ab:
    rows = []
    g = collections.defaultdict(list)
    for r in ab:
        g[(r["scheme"], r["tag"])].append(r)
    for (s, t), v in sorted(g.items(), key=lambda x: (x[0][1], x[0][0])):
        row = {"Scenario": t, "Variant": s}
        for k, lab, d in [("escalation_ms", "Escalation (ms)", 2), ("proc_latency_p95_ms", "Proc. p95 (ms)", 2),
                          ("wan_kbps", "WAN (kb/s)", 1), ("edge_cpu_util", "Edge CPU", 3), ("attacked_ward_p95_ms", "Attacked p95 (ms)", 2)]:
            m, c = ms([r.get(k) for r in v])
            row[lab] = fmt(m, c, d)
        rows.append(row)
    save(pd.DataFrame(rows), "tab_ablation", "Ablation")


# ---------------------------------------------------------------- large scale (10k-100k devices, shared 100 Mb/s WAN)
ls_ = load("largescale")
if ls_:
    LN = sorted({r["N"] for r in ls_})
    rows = []
    for s in SCH:
        for N in LN:
            v = [r for r in ls_ if r["scheme"] == s and r["N"] == N]
            if not v:
                continue
            e, ec = ms([r.get("escalation_ms") for r in v])
            w1, _ = ms([r.get("esc_within_1s") for r in v])
            w10, _ = ms([r.get("esc_within_10s") for r in v])
            wan, _ = ms([r.get("wan_kbps") for r in v])
            mi, _ = ms([r.get("events_missed") for r in v])
            rows.append({"Scheme": s, "N": N, "Escalation (ms)": fmt(e, ec, 1), "≤1 s (%)": f"{100 * w1:.1f}",
                         "≤10 s (%)": f"{100 * w10:.1f}", "Offered WAN (Mb/s)": f"{wan / 1e3:.1f}", "Missed": f"{mi:.0f}"})
    save(pd.DataFrame(rows), "tab_largescale", "Campus scale, 10k-100k devices, one shared 100 Mb/s uplink")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for s in SCH:
        e = [ms([r.get("escalation_ms") for r in ls_ if r["scheme"] == s and r["N"] == N])[0] for N in LN]
        w = [100 * ms([r.get("esc_within_1s") for r in ls_ if r["scheme"] == s and r["N"] == N])[0] for N in LN]
        ax[0].plot(np.array(LN) / 1e3, e, marker=MRK[s], color=COL[s], ms=3.5, lw=1.1, label=s)
        ax[1].plot(np.array(LN) / 1e3, w, marker=MRK[s], color=COL[s], ms=3.5, lw=1.1, label=s)
    ax[0].set_yscale("log"); ax[0].set_title("(a) Escalation latency (ms)"); ax[1].set_title("(b) Escalations delivered ≤ 1 s (%)")
    for a in ax:
        a.set_xlabel("devices (thousands)")
    ax[1].legend(fontsize=5.5)
    savefig(fig, "fig_largescale")
    big = max(LN)
    HEAD["largescale"] = {s: {"N": big, "escalation_ms": ms([r.get("escalation_ms") for r in ls_ if r["scheme"] == s and r["N"] == big])[0],
                              "within_1s": ms([r.get("esc_within_1s") for r in ls_ if r["scheme"] == s and r["N"] == big])[0]}
                          for s in SCH}

# ---------------------------------------------------------------- significance: HSFA-ES vs each comparator (per-seed values)
try:
    from scipy.stats import mannwhitneyu
    tests = []
    for N in (1000, 10000):
        for c in COMP:
            for k, lab, _ in METRICS:
                if k not in LOWER:
                    continue
                h = [r.get(k) for r in sc if r["scheme"] == "HSFA-ES" and r["N"] == N]
                b = [r.get(k) for r in sc if r["scheme"] == c and r["N"] == N]
                h = [x for x in h if x is not None and np.isfinite(x)]
                b = [x for x in b if x is not None and np.isfinite(x)]
                if len(h) < 3 or len(b) < 3:
                    continue
                st, p = mannwhitneyu(h, b, alternative="less")
                tests.append({"N": N, "vs": c, "Metric": lab, "U": st, "p": p,
                              "effect (Cliff's δ)": 2 * st / (len(h) * len(b)) - 1})
    if tests:
        df = pd.DataFrame(tests).sort_values("p").reset_index(drop=True)
        m = len(df)
        adj, run_max = [], 0.0
        for i, p in enumerate(df["p"]):                 # Holm step-down
            run_max = max(run_max, min(1.0, (m - i) * p)); adj.append(run_max)
        df["p (Holm)"] = adj
        df["HSFA-ES lower, significant"] = np.where(df["p (Holm)"] < 0.05, "yes", "no")
        df["p"] = df["p"].map(lambda x: f"{x:.2e}"); df["p (Holm)"] = df["p (Holm)"].map(lambda x: f"{x:.2e}")
        df["effect (Cliff's δ)"] = df["effect (Cliff's δ)"].map(lambda x: f"{x:+.2f}")
        df = df.drop(columns=["U"]).sort_values(["N", "vs", "Metric"])
        save(df, "tab_significance", "One-sided Mann-Whitney U, HSFA-ES lower than comparator, Holm-corrected (δ = -1: always lower)")
        HEAD["significant_wins"] = int((df["HSFA-ES lower, significant"] == "yes").sum())
        HEAD["tests"] = int(len(df))
except ImportError:
    print("scipy not available: significance tests skipped")

# ---------------------------------------------------------------- figures
Ns = sorted({r["N"] for r in sc})


def curve(ax, key, schemes, scale=1.0, logy=False):
    for s in schemes:
        m = [ms([r.get(key) for r in sc if r["scheme"] == s and r["N"] == N])[0] * scale for N in Ns]
        ax.plot(Ns, m, marker=MRK[s], color=COL[s], ms=3.5, lw=1.1, label=s)
    ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")


if sc:
    # Fig. 1: latency
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    curve(ax[0], "escalation_ms", SCH, logy=True); ax[0].set_title("(a) Escalation latency"); ax[0].set_ylabel("ms"); ax[0].set_xlabel("devices N")
    curve(ax[1], "proc_latency_p95_ms", SCH, logy=True); ax[1].set_title("(b) Processing latency, p95"); ax[1].set_xlabel("devices N")
    ax[1].legend(ncol=2, loc="best")
    savefig(fig, "fig_latency")
    # Fig. 2: resources
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3))
    curve(ax[0], "edge_cpu_util", [s for s in SCH if s != "Cloud-only"], scale=100); ax[0].set_title("(a) Edge CPU (%)")
    curve(ax[1], "energy_fog_J", SCH, logy=True); ax[1].set_title("(b) Fog/cloud CPU energy (J)")
    curve(ax[2], "wan_kbps", SCH, logy=True); ax[2].set_title("(c) WAN traffic (kb/s)")
    for a in ax:
        a.set_xlabel("devices N")
    ax[2].legend(ncol=1, fontsize=5.5)
    savefig(fig, "fig_resources")
    # Fig. 3: latency breakdown at the largest N
    Nb = max(Ns)
    parts = [("b_sensing_ms", "sensing"), ("b_wifi_ms", "Wi-Fi"), ("b_queue_edge_ms", "edge queue"),
             ("b_proc_edge_ms", "edge processing")]
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    left = np.zeros(len(SCH))
    for k, lab in parts:
        v = np.array([ms([r.get(k) for r in sc if r["scheme"] == s and r["N"] == Nb])[0] for s in SCH])
        v = np.nan_to_num(v)
        ax.barh(SCH, v, left=left, label=lab); left += v
    ax.set_xscale("symlog", linthresh=1.0); ax.set_xlabel(f"ms (N = {Nb:,})"); ax.legend(fontsize=5.5)
    savefig(fig, "fig_breakdown")

if thr:
    g = collections.defaultdict(list)
    for r in thr:
        g[(r["scheme"], r["offered_rps"])].append(r)
    rates = sorted({r["offered_rps"] for r in thr})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for s in [x for x in SCH if any(r["scheme"] == x for r in thr)]:
        gp = [np.mean([x["goodput_50ms_rps"] for x in g[(s, l)]]) / 1e3 for l in rates]
        cu = [np.mean([x["cpu_util"] for x in g[(s, l)]]) * 100 for l in rates]
        ax[0].plot(np.array(rates) / 1e3, gp, marker=MRK[s], color=COL[s], ms=3.5, lw=1.1, label=s)
        ax[1].plot(np.array(rates) / 1e3, cu, marker=MRK[s], color=COL[s], ms=3.5, lw=1.1, label=s)
    ax[0].plot(np.array(rates) / 1e3, np.array(rates) / 1e3, "k:", lw=0.8, label="offered")
    ax[0].set_title("(a) Goodput (answered ≤ 50 ms)"); ax[0].set_ylabel("k readings/s")
    ax[1].set_title("(b) Edge CPU utilisation (%)")
    for a in ax:
        a.set_xlabel("offered load (k readings/s)")
    ax[0].legend(fontsize=5.5)
    savefig(fig, "fig_throughput")

if ad:
    g = collections.defaultdict(list)
    for r in ad:
        if r["tag"].endswith("|10"):
            g[(r["scheme"], int(r["tag"].split("|")[1]))].append(r)
    Rs = sorted({k[1] for k in g})
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for s in sorted({k[0] for k in g}):
        y = [ms([x.get("attacked_ward_p95_ms") for x in g[(s, R)]])[0] for R in Rs]
        ax.plot(Rs, y, marker=MRK.get(s, "."), color=COL.get(s, None), ms=3.5, lw=1.1, label=s)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("attack rate (frames/s)"); ax.set_ylabel("attacked-ward p95 (ms)")
    ax.legend(fontsize=5.5)
    savefig(fig, "fig_adaptive")

# ---------------------------------------------------------------- headline text
lines = []
for N in (1000, 10000):
    h = {k: MEAN.get((N, "HSFA-ES", k), np.nan) for k, _, _ in METRICS}
    lines.append(f"N={N}: HSFA-ES escalation {h['escalation_ms']:.2f} ms, processing p95 {h['proc_latency_p95_ms']:.3f} ms, "
                 f"WAN {h['wan_kbps']:.1f} kb/s, edge CPU {100 * h['edge_cpu_util']:.2f}%, fog energy {h['energy_fog_J']:.1f} J")
    for c in COMP:
        b = {k: MEAN.get((N, c, k), np.nan) for k, _, _ in METRICS}
        lines.append(f"   vs {c}: escalation {b['escalation_ms']:.2f} ms, p95 {b['proc_latency_p95_ms']:.3f} ms, "
                     f"WAN {b['wan_kbps']:.1f} kb/s, edge CPU {100 * b['edge_cpu_util']:.2f}%, fog energy {b['energy_fog_J']:.1f} J")
if cap:
    lines.append("Edge capacity (readings/s answered within 50 ms, Pi-4-class edge, 2 cores): " +
                 ", ".join(f"{s} {v:,}" for s, v in sorted(cap.items(), key=lambda x: -x[1])))
if "largescale" in HEAD:
    lines.append("Largest scale: " + ", ".join(f"{s} {v['escalation_ms']:.1f} ms ({100 * v['within_1s']:.0f}% ≤1 s)"
                                              for s, v in HEAD["largescale"].items() if np.isfinite(v["escalation_ms"])))
if "tests" in HEAD:
    lines.append(f"Significance: HSFA-ES significantly lower in {HEAD['significant_wins']} of {HEAD['tests']} comparator tests (Holm, p<0.05)")
HEAD["headline"] = lines
json.dump(HEAD, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
open(os.path.join(OUT, "HEADLINE.txt"), "w").write("\n".join(lines) + "\n")
print("\n=== HEADLINE ===\n" + "\n".join(lines))
print("\nwritten to", OUT, ":", sorted(os.listdir(OUT)))