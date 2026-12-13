"""Paper figures for HSFA-ES (Elsevier version). Reads the notebook results only."""
import json, os, sys, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
L = lambda n: json.load(open(os.path.join(R, n + ".json")))

SCH = ["HSFA-ES", "Ghani'25", "Kaur'25", "Islam'25", "Two-tier", "Flat fog", "Cloud-only"]
COL = {"HSFA-ES": "#d7191c", "Ghani'25": "#2c7bb6", "Kaur'25": "#5e3c99", "Islam'25": "#e08214",
       "Two-tier": "#4d9221", "Flat fog": "#7f7f7f", "Cloud-only": "#333333"}
# HSFA-ES is drawn last, thick and in red; compared schemes are thinner, baselines dashed
LS = {"HSFA-ES": "-", "Ghani'25": "-", "Kaur'25": "-", "Islam'25": "-", "Two-tier": "--", "Flat fog": "--", "Cloud-only": ":"}


def sty(s):
    if s == "HSFA-ES":
        return dict(color=COL[s], ls="-", lw=2.6, marker=MRK[s], ms=5.5, mfc=COL[s], mec="white", mew=0.7, zorder=10, label=LAB.get(s, s))
    return dict(color=COL[s], ls=LS[s], lw=1.0, marker=MRK[s], ms=3.4, alpha=0.85, zorder=3, label=LAB.get(s, s))


def overlay(ax, x, y, s):
    """Hollow markers of a compared scheme drawn above HSFA-ES, so a scheme that coincides stays visible."""
    if s != "HSFA-ES":
        ax.plot(x, y, ls="none", marker=MRK[s], ms=4.2, mfc="none", mec=COL[s], mew=0.9, zorder=12)


def order(schemes):
    return [x for x in schemes if x != "HSFA-ES"] + (["HSFA-ES"] if "HSFA-ES" in schemes else [])
MRK = {"HSFA-ES": "o", "Ghani'25": "s", "Kaur'25": "^", "Islam'25": "v", "Two-tier": "D", "Flat fog": "x", "Cloud-only": "*"}
LAB = {"HSFA-ES": "HSFA-ES (ours)"}
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7.5, "font.family": "serif", "axes.grid": True, "grid.alpha": 0.3,
                     "legend.fontsize": 6.6, "axes.titlesize": 8.0, "lines.linewidth": 1.1, "lines.markersize": 3.6,
                     "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7})


def mean(rows, key):
    a = [r.get(key) for r in rows if r.get(key) is not None]
    a = [x for x in a if np.isfinite(x)]
    return float(np.mean(a)) if a else np.nan


def plot_lines(ax, data, key, Ns, schemes, scale=1.0):
    for s in order(schemes):
        y = [mean([r for r in data if r["scheme"] == s and r["N"] == N], key) * scale for N in Ns]
        ax.plot(Ns, y, **sty(s)); overlay(ax, Ns, y, s)


def save(fig, name):
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


# Fig. 3: campus scale -------------------------------------------------------------------------
ls = L("largescale")
LN = sorted({r["N"] for r in ls})
fig, ax = plt.subplots(1, 3, figsize=(7.1, 1.82))
x = np.array(LN) / 1e3
for s in order(SCH):
    rows = lambda N: [r for r in ls if r["scheme"] == s and r["N"] == N]
    for a, key, k in ((ax[0], "escalation_ms", 1), (ax[1], "esc_within_1s", 100), (ax[2], "wan_kbps", 1e-3)):
        y = [k * mean(rows(N), key) for N in LN]; a.plot(x, y, **sty(s)); overlay(a, x, y, s)
ax[0].set_yscale("log"); ax[0].set_ylabel("ms"); ax[0].set_title("(a) Escalation latency")
ax[1].set_ylabel("%"); ax[1].set_title("(b) Escalations delivered within 1 s"); ax[1].set_ylim(-4, 104)
ax[2].axhline(100, color="k", ls="--", lw=0.8); ax[2].text(10.5, 125, "uplink\n100 Mb/s", fontsize=5.6, va="bottom")
ax[2].set_yscale("log"); ax[2].set_ylabel("Mb/s"); ax[2].set_title("(c) Offered WAN load")
for a in ax:
    a.set_xlabel("devices (thousands)")
h, l = ax[0].get_legend_handles_labels(); h, l = h[::-1], l[::-1]
ax[1].legend(h, l, loc=(0.2, 0.1), fontsize=6.0, framealpha=0.95)
save(fig, "fig_scale")

# Fig. 4: nominal comparison 250-10k ------------------------------------------------------------
sc = L("scal")
Ns = sorted({r["N"] for r in sc})
fig, ax = plt.subplots(1, 4, figsize=(7.1, 1.9))
plot_lines(ax[0], sc, "escalation_ms", Ns, SCH); ax[0].set_yscale("log"); ax[0].set_title("(a) Escalation latency (ms)")
plot_lines(ax[1], sc, "proc_latency_p95_ms", Ns, SCH); ax[1].set_yscale("log"); ax[1].set_title("(b) Processing p95 (ms)")
plot_lines(ax[2], sc, "wan_kbps", Ns, SCH); ax[2].set_yscale("log"); ax[2].set_title("(c) WAN traffic (kb/s)")
plot_lines(ax[3], sc, "energy_fog_J", Ns, [s for s in SCH if s != "Islam'25"]); ax[3].set_yscale("log"); ax[3].set_title("(d) Fog/cloud CPU energy (J/min)")
for a in ax:
    a.set_xscale("log"); a.set_xlabel("devices N")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=7, fontsize=6.2, bbox_to_anchor=(0.5, 1.08), frameon=False)
save(fig, "fig_nominal")

# Fig. 5: edge capacity -------------------------------------------------------------------------
th = L("throughput")
g = collections.defaultdict(list)
for r in th:
    g[(r["scheme"], r["offered_rps"])].append(r)
rates = sorted({r["offered_rps"] for r in th})
fig, ax = plt.subplots(1, 2, figsize=(7.1, 1.7))
xr = np.array(rates) / 1e3
ax[0].plot(xr, xr, color="0.55", ls=":", lw=0.9, label="offered load", zorder=1)
for s in order(["HSFA-ES", "Ghani'25", "Kaur'25", "Islam'25", "Two-tier", "Flat fog"]):
    y0 = [np.mean([x["goodput_50ms_rps"] for x in g[(s, l)]]) / 1e3 for l in rates]
    y1 = [100 * np.mean([x["cpu_util"] for x in g[(s, l)]]) for l in rates]
    ax[0].plot(xr, y0, **sty(s)); overlay(ax[0], xr, y0, s); ax[1].plot(xr, y1, **sty(s)); overlay(ax[1], xr, y1, s)
ax[0].set_title("(a) Readings answered within 50 ms (k/s)"); ax[1].set_title("(b) Edge CPU utilisation (%)")
for a in ax:
    a.set_xlabel("offered load (k readings/s)")
h, l = ax[0].get_legend_handles_labels(); ax[0].legend(h[::-1], l[::-1], fontsize=6.0, ncol=2)
save(fig, "fig_capacity")

# Fig. 6: attack containment and adaptive attacker ----------------------------------------------
at = L("attack")
g = collections.defaultdict(list)
for r in at:
    a = r["attack"].get("0") or {}
    if a.get("containment_s") is not None:
        g[(r["scheme"], r["tag"].split("|")[0])].append(a["containment_s"])
kinds = ["DoS Attack", "Smurf Attack", "Nmap Port Scan"]
kl = ["DoS", "Smurf", "Port scan"]
fig, ax = plt.subplots(1, 2, figsize=(7.1, 1.7))
w = 0.26
for i, s in enumerate(["HSFA-ES", "Ghani'25", "Kaur'25"]):
    vals = [np.mean(g[(s, k)]) for k in kinds]
    ax[0].bar(np.arange(3) + (i - 1) * w, vals, w, color=COL[s], label=LAB.get(s, s), edgecolor="black", lw=0.8 if s == "HSFA-ES" else 0.4, alpha=1.0 if s == "HSFA-ES" else 0.75)
    for j, v in enumerate(vals):
        ax[0].text(j + (i - 1) * w, v * 1.08, f"{v:.1f}", ha="center", fontsize=6.0, fontweight="bold" if s == "HSFA-ES" else "normal", color=COL[s] if s == "HSFA-ES" else "black")
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(kl); ax[0].set_yscale("log"); ax[0].set_ylim(0.2, 60)
ax[0].set_ylabel("s"); ax[0].set_title("(a) Containment time (1-50 bots, mean)"); ax[0].legend(fontsize=6)
ad = L("adaptive")
ga = collections.defaultdict(list)
for r in ad:
    if r["tag"].startswith("rot|") and r["tag"].endswith("|10"):
        ga[(r["scheme"], int(r["tag"].split("|")[1]))].append(r)
Rs = sorted({k[1] for k in ga})
for s in order(["HSFA-ES", "Ghani'25", "Kaur'25"]):
    y = [mean(ga[(s, R)], "attacked_ward_p95_ms") for R in Rs]; ax[1].plot(Rs, y, **sty(s)); overlay(ax[1], Rs, y, s)
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("attack rate (frames/s)")
ax[1].set_ylabel("ms"); ax[1].set_title("(b) Attacked-ward p95, identity-rotating attacker")
h, l = ax[1].get_legend_handles_labels(); ax[1].legend(h[::-1], l[::-1], fontsize=6, loc="upper left")
save(fig, "fig_security")
print("ok", sorted(os.listdir(OUT)))
