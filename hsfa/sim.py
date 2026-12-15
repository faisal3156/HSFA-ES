"""Trace-driven, calibrated simulator of HSFA-ES and the compared architectures.

Design
------
* Workload: every device replays real WUSTL-EHMS-2020 benign biometrics (1 Hz) from a
  random offset; 60 % of devices also stream ECG, sized from real MIT-BIH record-100
  windows (delta + zlib per second). Attack traffic replays ECU-IoHT packet traces.
* Clinical and security decisions (NEWS2 escalation, plausibility, trust, token-bucket
  admission control, blocking) execute the real implementation in hsfa.logic / hsfa.core.
* Service times at every node are sampled from the empirical distributions measured by
  hsfa.calibrate on the real implementation, multiplied by a hardware-class factor.
* Queues are FIFO; with no feedback between stages, departure times are computed exactly
  by the Lindley recursion (single server) or an earliest-free-server rule (k servers),
  stage by stage, in arrival order.
"""
from __future__ import annotations

import heapq
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

from .datasets import benign_stream, ecg_packet_sizes, ecu_trace, to_reading, wustl_arrays
from .logic import (EMERGENCY, URGENT, AdmissionPolicy, Escalator, ForwardingPolicy, PlausibilityChecker,
                    SourceGuard, TrustManager)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAL = json.load(open(os.path.join(HERE, "data", "calib.json")))
S_US = {k: np.asarray(v) for k, v in CAL["samples_us"].items()}
SIZES = CAL["sizes_B"]

# transport overheads (bytes on the wire per application message)
OVH = {"mqtt": 2 + 2 + 12 + 20 + 20 + 34,     # MQTT fixed hdr + topic len + topic + TCP + IPv4 + 802.11 MAC/LLC
       "coap": 4 + 4 + 8 + 8 + 20 + 34,       # CoAP hdr + token + options + UDP + IPv4 + MAC
       "http2": 9 + 24 + 20 + 20 + 34,        # frame hdr + HPACK-compressed headers + TCP + IPv4 + MAC
       "lan": 20 + 20 + 18}                   # fog-to-fog over Ethernet (TCP/IP + Ethernet)


@dataclass
class Net:
    wifi_bps: float = 50e6
    wifi_frame_us: float = 60.0      # per-frame MAC overhead (preamble, SIFS/ACK, avg backoff)
    wifi_prop_ms: float = 0.5
    wifi_jitter_ms: float = 0.5
    wifi_loss: float = 0.005
    wifi_retx_ms: float = 1.0
    lan_bps: float = 1e9
    lan_prop_ms: float = 0.2         # edge <-> T2
    core_prop_ms: float = 0.5        # T2 <-> T3
    wan_bps: float = 100e6           # hospital uplink (shared)
    wan_prop_ms: float = 20.0
    wan_jitter_ms: float = 5.0


@dataclass
class HW:
    dev: float = 10.0       # device-class slowdown vs. measurement host (gateway-class ARM)
    edge: float = 1.0       # edge fog (x86 mini-PC class) ; 3.0 ~ Raspberry-Pi-4 class
    t2: float = 1.0
    t3: float = 1.0
    cloud: float = 1.0
    edge_cores: int = 2
    t2_cores: int = 4
    t3_cores: int = 8
    cloud_cores: int = 32
    p_core_w: float = 15.0  # active power per fog/cloud core (marginal energy model)
    p_dev_w: float = 2.0    # active power of the device processor


@dataclass
class Scheme:
    name: str
    tiers: str                         # cloud | flat | two | three
    forward: str                       # all | cond | device_thr | alerts_only
    dev_ops: tuple = ("dev_seal",)    # per-reading device operations
    edge_ops: tuple = ("edge_data",)  # per-reading processing at the deciding node
    sec_bytes: int = 41                # security overhead per reading (header + tag / signature ...)
    alert_sign: str = "ed25519"          # signature on escalated alerts (ed25519 | rsa | ecdsa | none)
    hierarchy_sync: bool = True        # blacklist / revocation sync via T2/T3 (else via cloud)
    admission_control: bool = True
    dynamic_keys: bool = True
    load_balance: bool = True
    guard_v2: bool = True              # evidence-based source blocking + ward budget (False = v1 rate-only guard)
    alert_fastpath: bool = False       # alert leaves on the authenticated F2F channel at once; the Ed25519
                                       # signature (non-repudiation) follows and is verified off the critical path
    cloud_minimise: bool = False       # T3 sends the cloud a minimised alert record + per-minute signed Merkle root
    attest_s: float = 0.0              # device -> T3 attestation period (0 = none); one batch per ward via T2
    cloud_batch_s: float = 0.0         # minimised cloud records are uploaded by T3 in one record per window
    sign_batch_s: float = 0.0          # fast path only: one Ed25519 signature per edge per window over the Merkle
                                       # root of its alerts (each alert gets an inclusion proof); 0 = per alert
    heal_epochs: int = 0               # self-healing re-key every n epochs (0 = none)
    block_s: float = 0.0               # blockchain block interval (0 = none)
    block_sign: str = "none"
    he_window_s: float = 0.0           # homomorphic aggregation window (unused by the compared schemes)
    policy: ForwardingPolicy = field(default_factory=ForwardingPolicy)
    proto: str = "mqtt"
    summary_s: float = 60.0
    alert_local: bool = False           # sensitivity only: alerts delivered to a clinician station on the hospital LAN
                                       # next to the deciding fog node (instead of the clinician tier of the design)
    stagger_batches: bool = False       # sensitivity only: spread the per-ward summary/attestation batches over
                                       # their period instead of sending all wards at the period boundary
    session_ops_edge: tuple = ("edge_adm",)
    session_ops_dev: tuple = ("dev_adm_req",)


def schemes() -> dict:
    nw = ForwardingPolicy()
    return {
        "HSFA-ES": Scheme("HSFA-ES", "three", "cond", dev_ops=("dev_seal_attest",), cloud_minimise=True,
                          alert_fastpath=True, attest_s=10.0, heal_epochs=10, sign_batch_s=5.0,
                          cloud_batch_s=1.0),
        "Cloud-only": Scheme("Cloud-only", "cloud", "all", dev_ops=("aead_seal",), edge_ops=("cloud_data",),
                             sec_bytes=5 + 16, alert_sign="ecdsa", hierarchy_sync=False,
                             session_ops_edge=("x25519_keygen", "x25519_shared", "ecdsa_sign", "hkdf"),
                             session_ops_dev=("x25519_keygen", "x25519_shared", "ecdsa_verify", "hkdf")),
        "Flat fog": Scheme("Flat fog", "flat", "all", hierarchy_sync=False),
        "Two-tier": Scheme("Two-tier", "two", "cond", hierarchy_sync=False),
        # Islam et al., Sci. Rep. 15:25655 (2025): device-side clinical thresholds (HR>120, SpO2<90),
        # AES-256 + SHA-256 integrity, RSA-2048 key exchange, One-Class SVM anomaly detection at the fog.
        "Islam'25": Scheme("Islam'25", "two", "device_thr", guard_v2=False, dev_ops=("aead_seal", "sha256_500B"),
                           edge_ops=("rx_parse_store", "aead_open", "sha256_500B", "ocsvm_infer", "logic_only"), sec_bytes=16 + 32,
                           alert_sign="rsa", hierarchy_sync=False,
                           session_ops_edge=("rsa_decrypt",), session_ops_dev=("rsa_encrypt",),
                           policy=ForwardingPolicy(hr_only=True, hr_threshold=120.0, spo2_threshold=90.0, persistence=1)),
        # Kaur et al., EURASIP JWCN (2025): zero trust (per-request RSA-2048 signature + SHA-256),
        # blockchain transaction log, SDN access control; all readings delivered for logging.
        "Kaur'25": Scheme("Kaur'25", "two", "all", guard_v2=False, dev_ops=("rsa_sign", "aead_seal", "sha256_500B"),
                          edge_ops=("rx_parse_store", "rsa_verify", "aead_open", "sha256_500B", "logic_only"), sec_bytes=16 + 256 + 32,
                          alert_sign="rsa", hierarchy_sync=False, block_s=1.0, block_sign="rsa_sign"),
        # Ghani et al., Sensors 25(24):7583 (2025): edge-enabled hybrid encryption for health information
        # exchange. ECDH (SECP224R1) key agreement + PBKDF2-HMAC-SHA256 key derivation, AES-256-CFB encryption
        # and HMAC-SHA256 integrity, executed at the network edge; records are sent to the remote party (cloud)
        # where the HMAC is verified and the data decrypted. Modelled favourably: one ECDH + PBKDF2 per session
        # (not per exchange), device-to-edge link protected with AEAD, every reading forwarded.
        "Ghani'25": Scheme("Ghani'25", "two", "all", guard_v2=False, dev_ops=("aead_seal",),
                           edge_ops=("rx_parse_store", "aead_open", "cfb_hmac_seal", "logic_only"), sec_bytes=16 + 32,
                           alert_sign="cfbhmac", hierarchy_sync=False,
                           session_ops_edge=("ecdh_p224", "pbkdf2_100k"), session_ops_dev=()),
    }


def baseline_bounds() -> dict:
    """Most favourable versions of the recent schemes: every cryptographic operation, signature, ledger
    and homomorphic step removed (zero security cost). Their architecture and forwarding are unchanged."""
    import copy
    out = {}
    for nm, sc in schemes().items():
        if nm not in ("Islam'25", "Kaur'25", "Ghani'25"):
            continue
        v = copy.deepcopy(sc)
        v.name = nm + " (no-crypto bound)"
        v.dev_ops = ()
        v.edge_ops = tuple(o for o in sc.edge_ops if o in ("rx_parse_store", "ocsvm_infer", "logic_only")) or ("logic_only",)
        v.alert_sign, v.block_s, v.block_sign, v.he_window_s, v.sec_bytes = "none", 0.0, "none", 0.0, 0
        v.session_ops_edge, v.session_ops_dev = (), ()
        out[v.name] = v
    return out


def ablations() -> dict:
    b = schemes()["HSFA-ES"]
    import copy
    out = {"HSFA-ES (full)": b}
    v = copy.deepcopy(b); v.name = "w/o hierarchy"; v.tiers = "two"; v.hierarchy_sync = False; out[v.name] = v
    v = copy.deepcopy(b); v.name = "w/o dynamic keys"; v.dynamic_keys = False; out[v.name] = v
    v = copy.deepcopy(b); v.name = "w/o conditional fwd"; v.forward = "all"; out[v.name] = v
    v = copy.deepcopy(b); v.name = "w/o load balancing"; v.load_balance = False; out[v.name] = v
    v = copy.deepcopy(b); v.name = "w/o admission ctrl"; v.admission_control = False; out[v.name] = v
    v = copy.deepcopy(b); v.name = "w/o guard v2"; v.guard_v2 = False; out[v.name] = v
    v = copy.deepcopy(b); v.name = "w/o alert fast-path"; v.alert_fastpath = False; out[v.name] = v
    v = copy.deepcopy(b); v.name = "per-alert signatures"; v.sign_batch_s = 0.0; out[v.name] = v
    return out


# ============================================================================ queue helpers
def edge_lb(arr, svc, k, t2_free, lan, t2_speed, thr):
    """Edge with vertical offloading: a reading whose local queueing delay would exceed `thr`
    is relayed over the LAN to the T2 aggregation fog (shared pool of T2 cores)."""
    free = [0.0] * k
    st = np.empty(len(arr)); dep = np.empty(len(arr)); noff = 0
    off = np.zeros(len(arr), bool)
    for i in range(len(arr)):
        f = free[0]
        if f - arr[i] > thr:
            g = heapq.heappop(t2_free)
            s = max(arr[i] + lan, g)
            d = s + svc[i] * t2_speed
            heapq.heappush(t2_free, d)
            st[i] = s; dep[i] = d + lan; noff += 1; off[i] = True
            continue
        heapq.heappop(free)
        s = arr[i] if arr[i] > f else f
        st[i] = s; d = s + svc[i]; dep[i] = d
        heapq.heappush(free, d)
    return st, dep, noff, off


def failover_time(rng, net, hw, n_dev, hb, miss):
    """Detection by missed heartbeats + re-admission storm of the ward's devices at the sibling edge."""
    detect = hb * miss + rng.random() * hb
    a = detect + rng.random(n_dev) * 0.2          # devices retry within 200 ms
    a = np.sort(a + draw(rng, "dev_adm_req", n_dev, hw.dev))
    air = (SIZES["adm_req"] + OVH["mqtt"]) * 8 / net.wifi_bps + net.wifi_frame_us * 1e-6
    arr = lindley(a, np.full(n_dev, air)) + net.wifi_prop_ms * 1e-3
    st, dp = multi_server(arr, draw(rng, "edge_adm", n_dev, hw.edge), hw.edge_cores)
    return float(dp.max() + net.wifi_prop_ms * 1e-3)


def lindley(arr: np.ndarray, svc: np.ndarray) -> np.ndarray:
    """Departure times of a single FIFO server (arr sorted)."""
    if len(arr) == 0:
        return arr
    S = np.cumsum(svc)
    Sprev = S - svc
    return S + np.maximum.accumulate(arr - Sprev)


def multi_server(arr: np.ndarray, svc: np.ndarray, k: int):
    """FIFO with k identical servers; returns (start, departure)."""
    free = [0.0] * k
    st = np.empty(len(arr))
    dep = np.empty(len(arr))
    for i in range(len(arr)):
        f = heapq.heappop(free)
        s = arr[i] if arr[i] > f else f
        st[i] = s
        d = s + svc[i]
        dep[i] = d
        heapq.heappush(free, d)
    return st, dep


def tail_stats(lat_s) -> dict:
    """Extra descriptive statistics of per-alarm escalation latency (seconds in, ms out). No random draws."""
    x = np.asarray(lat_s, float)
    x = x[np.isfinite(x)] * 1e3
    if not len(x):
        return {}
    return {"escalation_p50_ms": float(np.median(x)), "escalation_std_ms": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
            "n_esc_over_10ms": int((x > 10).sum()), "n_esc_over_50ms": int((x > 50).sum()),
            "n_esc_over_100ms": int((x > 100).sum()), "n_esc_over_1s": int((x > 1000).sum())}


def draw(rng, key: str, n: int, factor: float) -> np.ndarray:
    s = S_US[key]
    return s[rng.integers(0, len(s), n)] * factor * 1e-6


def draw_ops(rng, ops, n, factor):
    out = np.zeros(n)
    for o in ops:
        out += draw(rng, o, n, factor)
    return out


def sign_cost(rng, kind: str, n: int, f: float):
    return {"ed25519": lambda: draw(rng, "edge_alert_sign", n, f), "rsa": lambda: draw(rng, "rsa_sign", n, f),
            "ecdsa": lambda: draw(rng, "ecdsa_sign", n, f), "cfbhmac": lambda: np.zeros(n),
            "none": lambda: np.zeros(n)}[kind]()   # cfbhmac: protection already in the per-reading edge_ops


def verify_cost(rng, kind: str, n: int, f: float):
    return {"ed25519": lambda: draw(rng, "core_alert_verify", n, f), "rsa": lambda: draw(rng, "rsa_verify", n, f),
            "ecdsa": lambda: draw(rng, "ecdsa_verify", n, f), "cfbhmac": lambda: draw(rng, "cfb_hmac_open", n, f),
            "none": lambda: np.zeros(n)}[kind]()


def sig_bytes(kind: str) -> int:
    return {"ed25519": SIZES["ed25519_sig"], "rsa": 256, "ecdsa": 72, "cfbhmac": 16 + 32, "none": 0}[kind]


# ============================================================================ workload
@dataclass
class Workload:
    N: int
    T: float
    warm: float
    rng: np.random.Generator
    dev_per_ward: int = 50
    ecg_frac: float = 0.6
    hot_ward_factor: float = 1.0      # >1: ward 0 has more devices (skew for load balancing)

    def build(self):
        bio, _ = benign_stream()
        L = len(bio)
        ecg = ecg_packet_sizes()
        N, rng = self.N, self.rng
        n_steps = int(self.T + self.warm)
        ward = np.minimum(np.arange(N) // self.dev_per_ward, max(0, math.ceil(N / self.dev_per_ward) - 1))
        if self.hot_ward_factor > 1:
            hot = int(min(N, self.dev_per_ward * self.hot_ward_factor))
            ward = np.where(np.arange(N) < hot, 0, 1 + (np.arange(N) - hot) // self.dev_per_ward)
        off = rng.integers(0, L, N)
        phase = rng.random(N)
        has_ecg = rng.random(N) < self.ecg_frac
        d = np.repeat(np.arange(N), n_steps)
        k = np.tile(np.arange(n_steps), N)
        t = phase[d] + k + rng.normal(0, 0.002, len(d))
        vidx = (off[d] + k) % L
        e0 = rng.integers(0, len(ecg) - 4, len(d))
        ecg_b = np.where(has_ecg[d], ecg[e0] + ecg[e0 + 1] + ecg[e0 + 2] + ecg[e0 + 3], 0)
        o = np.argsort(t, kind="stable")
        return dict(dev=d[o], k=k[o], t=t[o], vidx=vidx[o], ecg=ecg_b[o], ward=ward[d[o]], n_wards=int(ward.max()) + 1,
                    ward_of=ward, bio=bio)


# ============================================================================ escalation pre-pass
def escalations(wl: dict, pol: ForwardingPolicy, N: int):
    """Run the real NEWS2 escalator per device over its readings (timing independent).
    Returns per-message arrays: event level (0 none) and 'active' (patient in escalated state)."""
    bio = wl["bio"]
    ev = np.zeros(len(wl["t"]), np.int8)
    act = np.zeros(len(wl["t"]), bool)
    esc = [Escalator(pol) for _ in range(N)]
    devs, vidx = wl["dev"], wl["vidx"]
    cache = {}
    for i in range(len(devs)):
        vi = vidx[i]
        v = cache.get(vi)
        if v is None:
            v = cache[vi] = to_reading(bio[vi])
        e = esc[devs[i]]
        r = e.step(v)
        if r is not None:
            ev[i] = r
        act[i] = e.active >= URGENT
    return ev, act


def reference_events(wl: dict, N: int):
    """Clinical reference: NEWS2 >=5 or a red-flag parameter held >=3 s (RCP NEWS2 bands)."""
    return escalations(wl, ForwardingPolicy(), N)[0]


# ============================================================================ main run
def run(sch: Scheme, N: int, seed: int, T: float = 60.0, warm: float = 5.0, net: Net | None = None,
        hw: HW | None = None, attack: dict | None = None, fault: dict | None = None, wards_per_t2: int = 4,
        dev_per_ward: int = 50, hot_ward_factor: float = 1.0, keep_series: bool = False) -> dict:
    net, hw = net or Net(), hw or HW()
    rng = np.random.default_rng(seed)
    wl = Workload(N, T, warm, rng, dev_per_ward=dev_per_ward, hot_ward_factor=hot_ward_factor).build()
    n = len(wl["t"])
    W = wl["n_wards"]
    n_t2 = max(1, math.ceil(W / wards_per_t2))
    ovh = OVH[sch.proto]

    # --- clinical escalation (real logic, timing independent)
    ev, act = escalations(wl, sch.policy, N)
    ref = reference_events(wl, N) if sch.policy != ForwardingPolicy() else ev

    # --- device side (sensing component: device processing before transmission)
    dev_proc = draw_ops(rng, sch.dev_ops, n, hw.dev)
    t_tx = wl["t"] + dev_proc
    size = 32 + sch.sec_bytes + wl["ecg"] + ovh
    send = np.ones(n, bool)
    if sch.forward == "device_thr":       # Islam'25: device forwards only flagged readings (+ periodic summaries)
        send = act | (ev > 0)
    # periodic device summaries (Islam'25) / HE aggregates (he_window_s > 0) are added below

    # --- attack traffic injected into the ward channel / edge ingress
    atk = attack_traffic(attack, wl, rng, T, warm) if attack else None
    if atk is not None and attack.get("_pass", 1) == 1 and atk["kind"] == "Smurf Attack" and sch.admission_control:
        # pass 1 finds when each bot is blocked; pass 2 removes the broadcast replies it no longer triggers
        a1 = dict(attack); a1["_pass"] = 2
        r1 = run(sch, N, seed, T, warm, net, hw, a1, fault, wards_per_t2, dev_per_ward, hot_ward_factor)
        bt = r1["attack"][attack.get("ward", 0)].get("_block_t", {})
        keep = np.ones(len(atk["t"]), bool)
        for b, tb in bt.items():
            if b >= 1000 and b < 5000:
                bot = b - 1000
                resp = (atk["src"] >= 5000 + 100 * bot) & (atk["src"] < 5000 + 100 * (bot + 1))
                keep &= ~(resp & (atk["t"] > tb + 0.05))
        for k in ("t", "size", "src", "ward"):
            atk[k] = atk[k][keep]
        rng = np.random.default_rng(seed)  # identical benign workload in both passes
        wl = Workload(N, T, warm, rng, dev_per_ward=dev_per_ward, hot_ward_factor=hot_ward_factor).build()
        ev, act = escalations(wl, sch.policy, N)
        dev_proc = draw_ops(rng, sch.dev_ops, n, hw.dev)
        t_tx = wl["t"] + dev_proc

    # --- fault: edge crash -> failover
    fail = fault or {}

    # ============================== ward Wi-Fi uplink (per ward FIFO, shared by benign + attack frames)
    arr_edge = np.full(n, np.nan)
    wifi_wait = np.zeros(n)
    wifi_busy = np.zeros(W)
    for w in range(W):
        m = (wl["ward"] == w) & send
        idx = np.nonzero(m)[0]
        a = t_tx[idx]
        air = (size[idx] * 8 / net.wifi_bps) + net.wifi_frame_us * 1e-6
        lost = rng.random(len(idx)) < net.wifi_loss
        air = air + lost * (air + net.wifi_retx_ms * 1e-3)
        if atk is not None and w in atk["wards"]:
            at, asz = atk["t"][atk["ward"] == w], atk["size"][atk["ward"] == w]
            a2 = np.concatenate([a, at])
            air2 = np.concatenate([air, asz * 8 / net.wifi_bps + net.wifi_frame_us * 1e-6])
            o = np.argsort(a2, kind="stable")
            dep = np.empty(len(a2))
            dep[o] = lindley(a2[o], air2[o])
            dep_b = dep[: len(a)]
            atk.setdefault("wifi_dep", {})[w] = dep[len(a):]
            wifi_busy[w] = air2.sum()
        else:
            dep_b = lindley(a, air)
            wifi_busy[w] = air.sum()
        prop = (net.wifi_prop_ms + rng.random(len(idx)) * net.wifi_jitter_ms) * 1e-3
        arr_edge[idx] = dep_b + prop
        wifi_wait[idx] = dep_b - a

    res = dict(scheme=sch.name, N=N, seed=seed, wards=W)
    meas = (wl["t"] >= warm) & (wl["t"] < warm + T)

    if sch.tiers == "cloud":
        return finish_cloud(sch, wl, rng, net, hw, res, meas, arr_edge, t_tx, dev_proc, size, ev, act, ref, fail)

    # ============================== edge fog processing (per ward edge, k cores)
    svc = draw_ops(rng, sch.edge_ops, n, hw.edge) + np.where(wl["ecg"] > 0, draw(rng, "ecg_qrs", n, hw.edge), 0.0)
    # alert signing happens on the edge for escalation events (bedside actuation does not wait for it)
    sgn = np.where(ev > 0, sign_cost(rng, sch.alert_sign, n, hw.edge), 0.0)
    if sch.alert_fastpath and sch.sign_batch_s > 0 and sch.tiers == "three":
        sgn = np.zeros(n)        # signatures are made per window over a Merkle root (accounted in upstream)
    dec = np.full(n, np.nan)        # time the reading is accepted and the decision is taken at the edge
    edge_dep = np.full(n, np.nan)   # time the (signed) alert / forwarded copy leaves the edge
    edge_wait = np.zeros(n)
    edge_busy = np.zeros(W)
    blocked_info = {}
    lost_fail = np.zeros(n, bool)
    t2_free, offloaded, lb_thr = {}, 0, 0.005   # offload when the local queueing delay would exceed 5 ms
    if fail.get("edge_crash") is not None:
        fw, ft = fail["edge_crash"]
    else:
        fw, ft = None, None
    for w in range(W):
        idx = np.nonzero((wl["ward"] == w) & send)[0]
        a = arr_edge[idx]
        s = svc[idx] + sgn[idx]
        if atk is not None and w in atk["wards"]:
            out = edge_with_attack(sch, atk, w, a, s, idx, wl, rng, hw, ev)
            st, dp, blocked_info[w], busy_extra = out
            H = T + warm
            edge_busy[w] += busy_extra + float(np.sum(np.clip(dp, 0, H) - np.clip(st, 0, H)))
        else:
            o = np.argsort(a)
            if sch.load_balance and sch.tiers == "three":
                g = w // wards_per_t2
                st, dp, noff, offm = edge_lb(a[o], s[o], hw.edge_cores, t2_free.setdefault(g, [0.0] * hw.t2_cores),
                                             net.lan_prop_ms * 1e-3, hw.t2 / hw.edge, lb_thr)
                offloaded += noff
                loc = ~offm
            else:
                st, dp = multi_server(a[o], s[o], hw.edge_cores) if len(a) else (a, a)
                loc = np.ones(len(a), bool)
            H = T + warm
            edge_busy[w] += float(np.sum(np.clip(dp[loc], 0, H) - np.clip(st[loc], 0, H)))
            st_, dp_ = np.empty(len(a)), np.empty(len(a))
            st_[o], dp_[o] = st, dp
            st, dp = st_, dp_
        dec[idx] = st + svc[idx]
        edge_dep[idx] = dp
        edge_wait[idx] = st - a
        if fw is not None and w == fw:
            F = failover_time(rng, net, hw, int((wl["ward_of"] == w).sum()), fail.get("hb_s", 1.0), fail.get("hb_miss", 3))
            res_fail = {"failover_s": F}
            inwin = (a >= ft) & (a < ft + F)
            # buffered on the device, flushed in order after re-admission to the sibling edge
            flush = ft + F + np.cumsum(np.where(inwin, svc[idx], 0)) * inwin
            dec[idx] = np.where(inwin, flush + svc[idx], dec[idx])
            edge_dep[idx] = np.where(inwin, flush + svc[idx] + sgn[idx], edge_dep[idx])
            lost_fail[idx] = False
            fail["_res"] = res_fail

    # ============================== upstream (escalation, streaming, summaries)
    up = upstream(sch, wl, rng, net, hw, ev, act, edge_dep, dec, size, W, n_t2, wards_per_t2, T, warm, fail)

    # ============================== metrics
    alarm = dec + (net.wifi_prop_ms * 1e-3 + (64 + ovh) * 8 / net.wifi_bps + net.wifi_frame_us * 1e-6)
    evm = (ev > 0) & meas & ~lost_fail & ~np.isnan(dec)
    res.update(common_metrics(wl, meas, send, t_tx, dev_proc, wifi_wait, arr_edge, edge_wait, dec, size, net, T,
                              wifi_busy, edge_busy, hw, W))
    res["actuation_ms"] = float(np.nanmean((alarm - wl["t"])[evm]) * 1e3) if evm.any() else np.nan
    res["actuation_p95_ms"] = float(np.nanpercentile((alarm - wl["t"])[evm], 95) * 1e3) if evm.any() else np.nan
    res.update(up)
    res["n_events"] = int(evm.sum())
    res["events_ref"] = int(((ref > 0) & meas).sum())
    res["events_missed"] = int(missed_events(ref, ev, wl, meas, send))
    res["edge_cpu_util"] = float(min(1.0, edge_busy.max() / (hw.edge_cores * (T + warm))))
    res["edge_offered_load"] = float((svc + sgn)[send].reshape(-1)[wl["ward"][send] == 0].sum() / (hw.edge_cores * (T + warm)))
    res["edge_cpu_util_mean"] = float(edge_busy.mean() / (hw.edge_cores * (T + warm)))
    _s = (svc + sgn)[send & meas]
    res["edge_svc_ms"] = float(_s.mean() * 1e3) if len(_s) else np.nan
    res["edge_capacity_rps"] = float(hw.edge_cores / _s.mean()) if len(_s) and _s.mean() > 0 else np.nan
    _m = meas & send & ~np.isnan(dec)
    _lat = (dec - wl["t"])[_m]
    for _d in (50, 100):
        res[f"goodput_{_d}ms_rps"] = float((_lat <= _d * 1e-3).sum() / T)
    res["offered_rps"] = float((meas & send).sum() / T)
    res["energy_fog_J"] = float((edge_busy.sum() + up.get("_busy_up", 0.0)) * hw.p_core_w)
    res["energy_dev_mJ_per_dev_s"] = float(dev_proc[meas].sum() * hw.p_dev_w / N / T * 1e3)
    res["lost_failover"] = int((lost_fail & meas).sum())
    if fail.get("_res"):
        res.update(fail["_res"])
        w0, t0 = fail["edge_crash"]
        mw = (wl["ward"] == w0) & (wl["t"] >= t0) & (wl["t"] < t0 + fail["_res"]["failover_s"] + 5)
        res["max_delay_crash_ward_s"] = float(np.nanmax((dec - wl["t"])[mw])) if mw.any() else 0.0
        ok = (wl["ward"] == w0) & (wl["t"] >= t0) & ((dec - wl["t"]) < 0.01)
        res["recovery_s"] = float(wl["t"][ok].min() - t0) if ok.any() else float("nan")
    res["offloaded_frac"] = float(offloaded / max(1, int(send.sum())))
    if blocked_info:
        res["attack"] = blocked_info
    if keep_series:
        res["_series"] = dict(t=wl["t"][meas], lat=(dec - wl["t"])[meas], ward=wl["ward"][meas])
    res.pop("_busy_up", None)
    return res


def missed_events(ref, ev, wl, meas, send):
    """Reference escalation episodes not escalated by the scheme within +-5 readings of the same device."""
    r = np.nonzero((ref > 0) & meas)[0]
    if len(r) == 0:
        return 0
    got = set()
    e = np.nonzero(ev > 0)[0]
    by_dev = {}
    for i in e:
        by_dev.setdefault(wl["dev"][i], []).append(wl["k"][i])
    miss = 0
    for i in r:
        ks = by_dev.get(wl["dev"][i], [])
        if not any(abs(kk - wl["k"][i]) <= 5 for kk in ks):
            miss += 1
    return miss


def common_metrics(wl, meas, send, t_tx, dev_proc, wifi_wait, arr_edge, edge_wait, dec, size, net, T, wifi_busy,
                   edge_busy, hw, W):
    m = meas & send & ~np.isnan(dec)
    lat = (dec - wl["t"])[m]
    return {
        "proc_latency_ms": float(lat.mean() * 1e3) if len(lat) else np.nan,
        "proc_latency_p95_ms": float(np.percentile(lat, 95) * 1e3) if len(lat) else np.nan,
        "b_sensing_ms": float(dev_proc[m].mean() * 1e3),
        "b_wifi_ms": float((arr_edge - t_tx)[m].mean() * 1e3),
        "b_queue_edge_ms": float(edge_wait[m].mean() * 1e3),
        "b_proc_edge_ms": float((dec - arr_edge - edge_wait)[m].mean() * 1e3),
        "throughput_rps": float(m.sum() / T),
        "wifi_util_max": float(wifi_busy.max() / (T + 5)),
        "wifi_bytes_per_dev_s": float(size[meas & send].sum() / (len(np.unique(wl["dev"]))) / T),
    }


# ---------------------------------------------------------------------------- upstream tiers
def upstream(sch, wl, rng, net, hw, ev, act, edge_dep, dec, size, W, n_t2, wpt2, T, warm, fail):
    """Alerts, streamed escalated readings and periodic summaries above the edge."""
    out = {}
    lan_ovh = OVH["lan"]
    meas = (wl["t"] >= warm) & (wl["t"] < warm + T)
    fast = sch.alert_fastpath and sch.tiers == "three"
    body_b = SIZES["alert"] - SIZES["ed25519_sig"]          # measured alert body (58 B: ids, level, time, reading)
    alert_b = body_b + (0 if fast else sig_bytes(sch.alert_sign)) + 28  # alert body (+ signature) + hop header/tag
    # 10-s ECG context travels with an alert (real compressed sizes, ~10 windows of 1 s)
    ecg_ctx = 10 * np.median(ecg_packet_sizes()) * 4
    alerts = np.nonzero((ev > 0) & ~np.isnan(edge_dep))[0]
    if sch.forward == "all":
        stream = np.nonzero(~np.isnan(edge_dep))[0]
    elif sch.forward in ("cond", "device_thr"):
        stream = np.nonzero(act & ~np.isnan(edge_dep) & (ev == 0))[0]
    else:  # alerts_only
        stream = np.array([], int)
    # message list for the upstream path: (ready time, bytes, kind, origin index, ward)
    ready, nbytes, kind, orig = [], [], [], []
    ready.append(dec[alerts] if fast else edge_dep[alerts]); nbytes.append(np.full(len(alerts), alert_b + ecg_ctx)); kind.append(np.full(len(alerts), 1)); orig.append(alerts)
    sign_busy = 0.0
    if fast and sch.sign_batch_s > 0 and len(alerts):
        # one signature per (ward, window) over the Merkle root of the window's alerts, plus one inclusion
        # proof per alert; it leaves at the end of the window, once signed, and is verified once at T3
        B = sch.sign_batch_s
        win = np.floor(dec[alerts] / B).astype(int)
        keys = wl["ward"][alerts] * 10 ** 7 + win
        uk, first, cnt = np.unique(keys, return_index=True, return_counts=True)
        sc_w = sign_cost(rng, sch.alert_sign, len(uk), hw.edge)
        sign_busy = float(sc_w.sum() + len(alerts) * float(np.mean(S_US["merkle_100"])) / 100 * 1e-6 * hw.edge)
        proof = 32 * np.ceil(np.log2(np.maximum(2, cnt)))
        ready.append((win[first] + 1) * B + sc_w); nbytes.append(sig_bytes(sch.alert_sign) + 32 + 28 + cnt * (8 + proof))
        kind.append(np.full(len(uk), 5)); orig.append(alerts[first])
    elif fast:   # deferred signature of each alert: leaves when the edge has signed it, verified at T3
        ready.append(edge_dep[alerts]); nbytes.append(np.full(len(alerts), sig_bytes(sch.alert_sign) + 8 + 28)); kind.append(np.full(len(alerts), 5)); orig.append(alerts)
    sb = 32 + 28 + (wl["ecg"][stream] if sch.forward == "all" else 0)
    ready.append(edge_dep[stream]); nbytes.append(np.full(len(stream), 0) + sb); kind.append(np.full(len(stream), 2)); orig.append(stream)
    # periodic summaries: one batch per ward every summary_s (measured bytes per device)
    per_ward = np.bincount(wl["ward_of"], minlength=W)
    ts = np.arange(warm, warm + T + 1e-9, sch.summary_s)
    if sch.forward != "all":
        for w in range(W):
            off = (w / W) * sch.summary_s if sch.stagger_batches else 0.0
            ready.append(ts + off + rng.random(len(ts)) * 1e-3); nbytes.append(np.full(len(ts), SIZES["summary_per_device"] * per_ward[w] + 28))
            kind.append(np.full(len(ts), 3)); orig.append(np.full(len(ts), -1 - w))
    if sch.attest_s > 0 and sch.tiers == "three":   # attestations: one relayed batch per ward per period
        ta = np.arange(warm, warm + T + 1e-9, sch.attest_s)
        for w in range(W):
            off = (w / W) * sch.attest_s if sch.stagger_batches else 0.0
            ready.append(ta + off + rng.random(len(ta)) * 1e-3); nbytes.append(np.full(len(ta), SIZES["attest"] * per_ward[w] + 28))
            kind.append(np.full(len(ta), 6)); orig.append(np.full(len(ta), -1 - w))
    if sch.he_window_s > 0:   # homomorphic aggregates (not used by any current scheme)
        for w in range(W):
            ready.append(ts); nbytes.append(np.full(len(ts), 4 * 512 * per_ward[w])); kind.append(np.full(len(ts), 4)); orig.append(np.full(len(ts), -1 - w))
    ready = np.concatenate(ready); nbytes = np.concatenate(nbytes).astype(float); kind = np.concatenate(kind); orig = np.concatenate(orig)
    ward_of_msg = np.where(orig >= 0, wl["ward"][np.maximum(orig, 0)], -1 - orig)
    busy_up = 0.0

    if sch.tiers == "three":
        # edge -> T2 (LAN), T2 CPU (hop open + relay/log + re-seal), T2 -> T3, T3 CPU (verify alert)
        t2 = ward_of_msg // wpt2
        t2_arr = np.full(len(ready), np.nan)
        for g in range(n_t2):
            m = np.nonzero(t2 == g)[0]
            o = m[np.argsort(ready[m])]
            dep = lindley(ready[o], nbytes[o] * 8 / net.lan_bps)
            t2_arr[o] = dep + net.lan_prop_ms * 1e-3
        s2 = draw(rng, "hop_open_alert", len(ready), hw.t2) + draw(rng, "hop_seal_alert", len(ready), hw.t2)
        t2_dec = np.full(len(ready), np.nan)
        t2_dep = np.full(len(ready), np.nan)
        for g in range(n_t2):
            m = np.nonzero(t2 == g)[0]
            o = m[np.argsort(t2_arr[m])]
            st, dp = multi_server(t2_arr[o], s2[o], hw.t2_cores)
            t2_dec[o] = dp
            t2_dep[o] = dp
        busy_up += s2.sum() * 1.0
        # urgent alerts and streamed readings are delivered to the ward/department station at T2;
        # emergency alerts and summaries continue to T3 (hospital) and asynchronously to the cloud
        to_t3 = (kind == 3) | (kind == 4) | (kind == 1) | (kind == 5) | (kind == 6) | ((kind == 2) & (sch.forward == "all"))
        idx3 = np.nonzero(to_t3)[0]
        o = idx3[np.argsort(t2_dep[idx3])]
        t3_arr = np.full(len(ready), np.nan)
        t3_arr[o] = lindley(t2_dep[o], nbytes[o] * 8 / net.lan_bps) + net.core_prop_ms * 1e-3
        vsel = (kind == 5) if fast else (kind == 1)
        s3 = draw(rng, "hop_open_alert", len(ready), hw.t3) + np.where(vsel, verify_cost(rng, sch.alert_sign, len(ready), hw.t3), 0)
        if (kind == 6).any():   # T3 verifies every attestation of the batch (one HMAC each) and audits
            att_n = np.where(kind == 6, per_ward[np.clip(-1 - orig, 0, W - 1)], 0)
            s3 = s3 + att_n * float(np.mean(S_US["core_attest"])) * 1e-6 * hw.t3
        t3_dep = np.full(len(ready), np.nan)
        st, dp = multi_server(t3_arr[o], s3[o], hw.t3_cores)
        t3_dep[o] = dp
        busy_up += s3[o].sum()
        clin = np.where(kind == 1, t3_dep, t2_dec)   # clinician-facing delivery (alerts: hospital station at T3)
        cloud_src = t3_dep
        cloud_sel = o[(kind[o] != 5) & (kind[o] != 6)]   # deferred signatures and attestations stay in the hospital
    else:
        # flat / two-tier: edge -> cloud over the hospital LAN + WAN
        cloud_sel = np.argsort(ready)
        cloud_src = ready
        clin = None
    # hospital uplink (shared WAN) -> cloud CPU
    wan_bytes = nbytes + OVH["lan"]
    minimise = sch.cloud_minimise and sch.tiers == "three"
    if minimise:
        # T3 has verified the edge signature and keeps the ECG context in the hospital; the cloud
        # receives a minimised, AEAD-protected record (the alert body + 28 B hop) and, once a
        # minute, a T3 Ed25519 signature over the Merkle root of the records (non-repudiation).
        wan_bytes = np.where(kind == 1, body_b + 28 + OVH["lan"], wan_bytes).astype(float)
    first_in_batch = np.ones(len(ready), bool)
    if minimise and sch.cloud_batch_s > 0:
        # store-and-forward at T3: the minimised records of one window travel as one AEAD record, so the
        # per-message header is paid once per window (the clinician is served at T3; the cloud is storage)
        k1 = cloud_sel[kind[cloud_sel] == 1]
        if len(k1):
            cloud_src = cloud_src.copy()
            bt = np.ceil(cloud_src[k1] / sch.cloud_batch_s) * sch.cloud_batch_s
            cloud_src[k1] = bt
            _, fi = np.unique(bt, return_index=True)
            fb = np.zeros(len(k1), bool); fb[fi] = True
            first_in_batch[k1] = fb
            wan_bytes[k1] = body_b + fb * (28 + OVH["lan"])
    wan_out = fail.get("wan_outage")  # (t0, dur): messages buffered at the uplink
    src_t = cloud_src[cloud_sel]
    if wan_out is not None:
        t0, du = wan_out
        src_t = np.where((src_t >= t0) & (src_t < t0 + du), t0 + du, src_t)
    o2 = np.argsort(src_t)
    sel = cloud_sel[o2]
    dep = lindley(src_t[o2], wan_bytes[sel] * 8 / net.wan_bps)
    c_arr = dep + (net.wan_prop_ms + rng.random(len(sel)) * net.wan_jitter_ms) * 1e-3
    sc = draw(rng, "hop_open_alert", len(sel), hw.cloud) * first_in_batch[sel] + np.where((kind[sel] == 1) & (not minimise),
                                                                    verify_cost(rng, sch.alert_sign, len(sel), hw.cloud), 0)
    st, c_dep = multi_server(c_arr, sc, hw.cloud_cores)
    busy_up += sc.sum()
    cloud_done = np.full(len(ready), np.nan)
    cloud_done[sel] = c_dep
    if clin is None:
        clin = cloud_done
        if sch.alert_local:
            # alert leaves the deciding node, crosses one hospital-LAN link to the ward/department station, whose
            # verification of the alert's protection is drawn last (default runs draw nothing here)
            k1 = kind == 1
            loc = ready + nbytes * 8 / net.lan_bps + net.lan_prop_ms * 1e-3
            loc = loc + np.where(k1, verify_cost(rng, sch.alert_sign, len(ready), hw.t2), 0.0)
            clin = np.where(k1, loc, clin)
    t_gen = np.where(orig >= 0, wl["t"][np.maximum(orig, 0)], ready)
    am = (kind == 1) & meas[np.maximum(orig, 0)] & (orig >= 0)
    sm = (kind == 2) & meas[np.maximum(orig, 0)] & (orig >= 0)
    out["escalation_ms"] = float(np.nanmean((clin - t_gen)[am]) * 1e3) if am.any() else np.nan
    out["escalation_p95_ms"] = float(np.nanpercentile((clin - t_gen)[am], 95) * 1e3) if am.any() else np.nan
    for _q, _k in ((99, "p99"), (99.9, "p999")):   # latency tails (no random draws: other metrics unchanged)
        out[f"escalation_{_k}_ms"] = float(np.nanpercentile((clin - t_gen)[am], _q) * 1e3) if am.any() else np.nan
    out["escalation_max_ms"] = float(np.nanmax((clin - t_gen)[am]) * 1e3) if am.any() else np.nan
    out["n_escalations_measured"] = int(am.sum())
    out.update(tail_stats((clin - t_gen)[am]))
    if sch.tiers == "three" and am.any():   # urgent alerts reach the ward/department station at T2 first
        out["escalation_t2_ms"] = float(np.nanmean((t2_dec - t_gen)[am]) * 1e3)
        out["escalation_t2_p99_ms"] = float(np.nanpercentile((t2_dec - t_gen)[am], 99) * 1e3)
    if sch.tiers == "three" and am.any():   # where the slowest 1% of alarms wait (no random draws)
        _l = (clin - t_gen)[am]; _q = np.nanpercentile(_l, 99); _sl = np.nonzero(am)[0][_l >= _q]
        out["tail_n"] = int(len(_sl))
        out["tail_wait_t2t3_link_ms"] = float(np.nanmean(t3_arr[_sl] - t2_dep[_sl]) * 1e3)
        out["tail_wait_t3_cpu_ms"] = float(np.nanmean(t3_dep[_sl] - t3_arr[_sl]) * 1e3)
        out["tail_before_t3_ms"] = float(np.nanmean(t2_dep[_sl] - t_gen[_sl]) * 1e3)
        if sch.attest_s > 0:   # share of these alarms that reach T3 within 1 s after an attestation-batch boundary
            ph = np.mod(t3_arr[_sl] - warm, sch.attest_s)
            out["tail_share_after_attest_batch"] = float(np.mean(ph < 1.0)) if not sch.stagger_batches else np.nan
    _el = (clin - t_gen)[am]
    for _d in (1, 10):
        out[f"esc_within_{_d}s"] = float(np.mean(np.nan_to_num(_el, nan=np.inf) <= _d)) if am.any() else np.nan
    out["cloud_record_ms"] = float(np.nanmean((cloud_done - t_gen)[am]) * 1e3) if am.any() else np.nan
    out["stream_ms"] = float(np.nanmean((clin - t_gen)[sm]) * 1e3) if sm.any() else np.nan
    out["b_escalation_transit_ms"] = float(np.nanmean((clin - ready)[am]) * 1e3) if am.any() else np.nan
    inwin = (src_t >= warm) & (src_t < warm + T)
    out["wan_kbps"] = float(wan_bytes[sel][inwin[o2]].sum() * 8 / T / 1e3)
    out["wan_msgs_per_s"] = float(inwin.sum() / T)
    if minimise:
        n_roots = max(1, int(T // 60))
        root_b = SIZES["ed25519_sig"] + 32 + 28 + OVH["lan"]
        out["wan_kbps"] += n_roots * root_b * 8 / T / 1e3
        out["wan_msgs_per_s"] += n_roots / T
        busy_up += float(draw(rng, "merkle_100", n_roots, hw.t3).sum() + draw(rng, "edge_alert_sign", n_roots, hw.t3).sum()
                         + draw(rng, "core_alert_verify", n_roots, hw.cloud).sum())
    busy_up += sign_busy
    if sch.heal_epochs > 0:   # self-healing re-key: one decapsulation per device every heal_epochs epochs (60 s)
        busy_up += float(np.mean(S_US["edge_heal"])) * 1e-6 * hw.edge * int(per_ward.sum()) * T / (60.0 * sch.heal_epochs)
    out["_busy_up"] = busy_up
    if wan_out:
        buf = (cloud_src[sel] >= wan_out[0]) & (cloud_src[sel] < wan_out[0] + wan_out[1])
        out["cloud_backlog_flush_s"] = float(c_dep[buf].max() - (wan_out[0] + wan_out[1])) if buf.any() else 0.0
        out["cloud_backlog_msgs"] = int(buf.sum())
    else:
        out["cloud_backlog_flush_s"] = 0.0
    # blockchain blocks (Kaur'25): Merkle root + block signature every block_s at the fog
    if sch.block_s > 0:
        nb = int(T / sch.block_s) * W
        out["_busy_up"] += (draw(rng, "merkle_100", nb, hw.edge).sum() + draw(rng, sch.block_sign, nb, hw.edge).sum())
    return out


def finish_cloud(sch, wl, rng, net, hw, res, meas, arr_ap, t_tx, dev_proc, size, ev, act, ref, fail):
    """Cloud-only: every reading crosses the hospital uplink; decisions and alarms come from the cloud."""
    n = len(wl["t"])
    src_t = arr_ap.copy()
    wan_out = fail.get("wan_outage")
    lost = np.zeros(n, bool)
    if wan_out is not None:
        t0, du = wan_out
        lost = (src_t >= t0) & (src_t < t0 + du)     # no local processing: readings are buffered (late)
        src_t = np.where(lost, t0 + du, src_t)
    o = np.argsort(src_t)
    wb = size + OVH["lan"] - 34
    dep = np.empty(n)
    dep[o] = lindley(src_t[o], wb[o] * 8 / net.wan_bps)
    c_arr = dep + (net.wan_prop_ms + rng.random(n) * net.wan_jitter_ms) * 1e-3
    svc = draw_ops(rng, sch.edge_ops, n, hw.cloud) + np.where(wl["ecg"] > 0, draw(rng, "ecg_qrs", n, hw.cloud), 0.0)
    o = np.argsort(c_arr)
    st, dp = multi_server(c_arr[o], svc[o], hw.cloud_cores)
    dec = np.empty(n); dec[o] = st + svc[o]
    wait = np.empty(n); wait[o] = st - c_arr[o]
    back = dec + (net.wan_prop_ms + rng.random(n) * net.wan_jitter_ms) * 1e-3 + net.wifi_prop_ms * 1e-3 + \
        (64 + OVH["mqtt"]) * 8 / net.wifi_bps
    m = meas & ~np.isnan(dec)
    evm = (ev > 0) & meas
    lat = (dec - wl["t"])[m]
    res.update({
        "proc_latency_ms": float(lat.mean() * 1e3), "proc_latency_p95_ms": float(np.percentile(lat, 95) * 1e3),
        "b_sensing_ms": float(dev_proc[m].mean() * 1e3), "b_wifi_ms": float((arr_ap - t_tx)[m].mean() * 1e3),
        "b_queue_edge_ms": float(wait[m].mean() * 1e3), "b_proc_edge_ms": float(svc[m].mean() * 1e3),
        "b_wan_ms": float((c_arr - src_t)[m].mean() * 1e3),
        "throughput_rps": float(m.sum() / (wl["t"][m].max() - wl["t"][m].min() + 1e-9)),
        "actuation_ms": float(np.mean((back - wl["t"])[evm]) * 1e3) if evm.any() else np.nan,
        "actuation_p95_ms": float(np.percentile((back - wl["t"])[evm], 95) * 1e3) if evm.any() else np.nan,
        "escalation_ms": float(np.mean((dec - wl["t"])[evm]) * 1e3) if evm.any() else np.nan,
        "escalation_p95_ms": float(np.percentile((dec - wl["t"])[evm], 95) * 1e3) if evm.any() else np.nan,
        "escalation_p99_ms": float(np.percentile((dec - wl["t"])[evm], 99) * 1e3) if evm.any() else np.nan,
        "escalation_p999_ms": float(np.percentile((dec - wl["t"])[evm], 99.9) * 1e3) if evm.any() else np.nan,
        "escalation_max_ms": float(np.max((dec - wl["t"])[evm]) * 1e3) if evm.any() else np.nan,
        "n_escalations_measured": int(evm.sum()),
        "esc_within_1s": float(np.mean((dec - wl["t"])[evm] <= 1.0)) if evm.any() else np.nan,
        **tail_stats((dec - wl["t"])[evm]),
        "esc_within_10s": float(np.mean((dec - wl["t"])[evm] <= 10.0)) if evm.any() else np.nan,
        "cloud_record_ms": float(np.mean((dec - wl["t"])[evm]) * 1e3) if evm.any() else np.nan,
        "b_escalation_transit_ms": 0.0,
        "wan_kbps": float(wb[meas].sum() * 8 / (meas.sum() / wl["dev"].max().__add__(1)) / 1e3),
        "wan_msgs_per_s": float(meas.sum() / (meas.sum() / (wl["dev"].max() + 1))),
        "edge_cpu_util": 0.0, "edge_cpu_util_mean": 0.0,
        "energy_fog_J": float(svc.sum() * hw.p_core_w),
        "energy_dev_mJ_per_dev_s": float(dev_proc[meas].sum() * hw.p_dev_w / res["N"] / (meas.sum() / res["N"]) * 1e3),
        "n_events": int(evm.sum()), "events_ref": int(((ref > 0) & meas).sum()), "events_missed": 0,
        "alerts_during_outage": int((evm & lost).sum()), "lost_failover": 0,
        "wifi_util_max": 0.0, "wifi_bytes_per_dev_s": float(size[meas].mean()),
        "cloud_backlog_flush_s": float(dec[lost].max() - (wan_out[0] + wan_out[1])) if (wan_out and lost.any()) else 0.0,
    })
    T = meas.sum() / res["N"]
    res["wan_kbps"] = float(wb[meas].sum() * 8 / T / 1e3)
    res["wan_msgs_per_s"] = float(meas.sum() / T)
    res["throughput_rps"] = float(m.sum() / T)
    return res


# ============================================================================ attacks
def attack_traffic(spec: dict, wl: dict, rng, T, warm):
    """Replay an ECU-IoHT attack trace inside one ward, starting at spec['t0'].
    spec: kind (Smurf Attack | DoS Attack | Nmap Port Scan | ARP Spoofing | Sybil), bots, t0, ward,
          amp (Smurf responders per request)."""
    kind, bots, t0 = spec["kind"], spec.get("bots", 1), spec.get("t0", warm + 10)
    w = spec.get("ward", 0)
    ts, szs, srcs = [], [], []
    if kind == "Rotating":
        # adaptive low-and-slow attacker: bogus DATA frames at an aggregate rate R, but every source
        # identity (MAC) sends only `per_src` frames and is then replaced, so that no single source
        # ever crosses a per-source threshold
        R, per = spec.get("rate", 1000.0), int(spec.get("per_src", 2))
        nn = int(R * (T + warm - t0))
        tt = t0 + np.sort(rng.random(nn)) * (T + warm - t0)
        ts.append(tt); szs.append(np.full(nn, SIZES["data"] + OVH["mqtt"]))
        srcs.append(100000 + np.arange(nn) // per)
    elif kind == "Sybil":
        rate = spec.get("rate", 200.0)  # forged admission requests per second per bot
        for b in range(bots):
            nn = int(rate * (T + warm - t0))
            tt = t0 + np.sort(rng.random(nn)) * (T + warm - t0)
            ts.append(tt); szs.append(np.full(nn, SIZES["adm_req"] + OVH["mqtt"])); srcs.append(np.full(nn, 1000 + b))
    else:
        tr_t, tr_l, _ = ecu_trace(kind)
        for b in range(bots):
            sh = rng.random() * 0.5
            tt = t0 + sh + tr_t
            keep = tt < warm + T
            ts.append(tt[keep]); szs.append(tr_l[keep] + 34); srcs.append(np.full(keep.sum(), 1000 + b))
            if kind == "Smurf Attack":     # broadcast echo-requests answered by unhardened ward devices
                amp = spec.get("amp", 10)
                for r in range(amp):
                    ts.append(tt[keep] + 1e-4 * (r + 1)); szs.append(tr_l[keep] + 34); srcs.append(np.full(keep.sum(), 5000 + 100 * b + r))
    t = np.concatenate(ts); s = np.concatenate(szs); src = np.concatenate(srcs)
    o = np.argsort(t)
    spec = dict(spec); spec["_H"] = T + warm
    return dict(t=t[o], size=s[o], src=src[o], ward=np.full(len(t), w), wards={w}, kind=kind, t0=t0, spec=spec)


def edge_with_attack(sch, atk, w, a, s, idx, wl, rng, hw, ev):
    """Edge ingress with benign + attack frames processed in arrival order through the real
    SourceGuard (token buckets, drop counting, ACL blocking)."""
    wa = atk["ward"] == w
    at = atk["wifi_dep"][w] + 0.5e-3
    asrc = atk["src"][wa]
    kind = atk["kind"]
    n_b, n_a = len(a), len(at)
    allt = np.concatenate([a, at])
    o = np.argsort(allt, kind="stable")
    guard = SourceGuard(AdmissionPolicy(v2=sch.guard_v2))
    acl_delay = 0.05   # s to install the ACL at the ward access point
    block_t = {}
    # attack frame costs: unauthenticated frame rejection (or admission attempt for Sybil)
    rej = draw(rng, "edge_reject_nosession", n_a, hw.edge)
    if kind == "Sybil":
        rej = draw(rng, "edge_adm", n_a, hw.edge) * 0 + draw(rng, "hmac", n_a, hw.edge) + rej  # HMAC check fails before decaps
    if kind in ("DoS Attack", "Rotating"):
        rej = rej + draw(rng, "aead_open", n_a, hw.edge)
    if kind == "Rotating":
        # a scheme that authenticates every request with a public-key signature must verify the
        # (junk) signature of an unknown sender before it can reject the frame
        pk = {"rsa_sign": "rsa_verify", "ed25519_sign": "ed25519_verify"}
        for op in sch.dev_ops:
            if op in pk:
                rej = rej + draw(rng, pk[op], n_a, hw.edge)  # bogus DATA frames up to the tag check
    blk = draw(rng, "edge_reject_blocked", n_a, hw.edge)
    svc_all = np.concatenate([s, rej])
    dev_src = wl["dev"][idx]
    is_atk = np.zeros(n_b + n_a, bool); is_atk[n_b:] = True
    src_all = np.concatenate([dev_src, asrc])
    keep = np.ones(n_b + n_a, bool)
    _last_block = {}
    first_block = None
    benign_blocked = set()
    for j in o:
        t = allt[j]
        if is_atk[j]:
            sname = ("A", src_all[j])
            if sch.admission_control:
                if guard.is_blocked(sname, t) and t >= _last_block.get(sname, 1e18) + acl_delay:
                    keep[j] = False          # dropped at the AP, never reaches the edge CPU
                    continue
                if guard.is_blocked(sname, t):
                    svc_all[j] = blk[j - n_b]
                    continue
                wd0 = guard.ward_drops
                ok = guard.admit(sname, t, authenticated=False, kind="adm" if kind == "Sybil" else "data")
                if guard.ward_drops > wd0:
                    svc_all[j] = blk[j - n_b]   # over the ward budget: dropped before any crypto
                    if guard.is_blocked(sname, t):
                        _last_block[sname] = t
                        if sname not in block_t:
                            block_t[sname] = guard.blocked[sname]
                            first_block = first_block or guard.blocked[sname]
                    continue
                # every attack frame fails authentication at the edge (forged admission HMAC, frame
                # without a session, bogus tag), exactly as in hsfa.core; over-rate frames are dropped
                guard.note_failure(sname, t)
                if guard.is_blocked(sname, t):
                    _last_block[sname] = t
                if sname in guard.blocked and sname not in block_t:
                    block_t[sname] = guard.blocked[sname]
                    first_block = first_block or guard.blocked[sname]
        else:
            if sch.admission_control and not guard.admit(("D", src_all[j]), t, authenticated=True):
                benign_blocked.add(src_all[j])
    sel = np.nonzero(keep)[0]
    oo = sel[np.argsort(allt[sel], kind="stable")]
    st_k, dp_k = multi_server(allt[oo], svc_all[oo], hw.edge_cores)
    st = np.full(n_b + n_a, np.nan); dp = np.full(n_b + n_a, np.nan)
    st[oo], dp[oo] = st_k, dp_k
    t0 = atk["t0"]
    n_src = len(np.unique(asrc))
    reached = keep[n_b:]
    info = {"attack_frames": int(n_a), "frames_reaching_edge": int(reached.sum()),
            "sources": int(n_src), "sources_blocked": int(len(block_t)),
            "detect_rate_sources": float(len(block_t) / max(1, n_src)),
            "bot_sources": int(sum(1 for x in np.unique(asrc) if 1000 <= x < 5000)),
            "bots_blocked": int(sum(1 for k in block_t if 1000 <= k[1] < 5000)),
            "containment_s": float(max(block_t.values()) + acl_delay - t0) if block_t else float("nan"),
            "first_block_s": float(first_block + acl_delay - t0) if first_block else float("nan"),
            "benign_devices_blocked": int(len(benign_blocked)),
            "benign_devices": int(len(np.unique(dev_src))),
            "fpr_devices": float(len(benign_blocked) / max(1, len(np.unique(dev_src)))),
            "_block_t": {int(k[1]): float(v) for k, v in block_t.items()}}
    H = float(atk["spec"].get("_H", 1e18))
    ra = np.nonzero(keep[n_b:])[0] + n_b
    busy_extra = float(np.sum(np.clip(dp[ra], 0, H) - np.clip(st[ra], 0, H)))
    return st[:n_b], dp[:n_b], info, busy_extra
