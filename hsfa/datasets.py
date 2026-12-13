"""Dataset loaders and workload builders.

WUSTL-EHMS-2020 (Hady et al., IEEE Access 2020): 16,318 flow records captured on a real
Enhanced Healthcare Monitoring System testbed, each with network-flow features and the
patient's biometrics (HR, pulse rate, SpO2, RR, SBP, DBP, temperature, ST), labelled
normal / Spoofing / Data Alteration (man-in-the-middle attacks).

ECU-IoHT (Ahmed et al., Ad Hoc Networks 2021): 111,207 packets from an IoHT testbed with
timestamps, labelled No Attack / Smurf / DoS / ARP spoofing / Nmap port scan.

MIT-BIH Arrhythmia record 100 (PhysioNet sample bundled with wfdb): used only to size
ECG waveform packets (real 360 Hz samples, delta + zlib compressed per 250 ms window).
"""
from __future__ import annotations

import os
import zlib
from functools import lru_cache

import numpy as np
import pandas as pd

DATA = os.environ.get("HSFA_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
BIO = ["Heart_rate", "Pulse_Rate", "SpO2", "Resp_Rate", "SYS", "DIA", "Temp", "ST"]


@lru_cache(maxsize=1)
def wustl() -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA, "wustl_ehms_2020.csv"))


def to_reading(r) -> dict:
    return dict(hr=float(r[0]), pr=float(r[1]), spo2=float(r[2]), rr=float(r[3]), sbp=float(r[4]),
                dia=float(r[5]), temp=float(r[6]), st=float(r[7]))


@lru_cache(maxsize=1)
def wustl_arrays():
    w = wustl()
    bio = w[BIO].to_numpy(dtype=float)
    lab = w["Attack Category"].to_numpy()
    size = w["SrcBytes"].to_numpy(dtype=int)
    return bio, lab, size


@lru_cache(maxsize=1)
def benign_stream():
    """Contiguous benign readings in capture order (attacks removed) + per-reading report size."""
    bio, lab, size = wustl_arrays()
    m = lab == "normal"
    return bio[m], size[m]


@lru_cache(maxsize=1)
def ecu() -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA, "ecu_ioht.csv"))


def ecu_trace(kind: str, burst_index: int = 0, min_pkts: int = 200):
    """Return (relative timestamps [s], packet lengths [B], source ids) for the largest
    bursts of an ECU-IoHT attack class. Bursts are separated by gaps > 5 s."""
    e = ecu()
    g = e[e["Type of attack"] == kind]
    t = g["Time"].to_numpy()
    gaps = np.where(np.diff(t) > 5)[0]
    starts, ends = np.r_[0, gaps + 1], np.r_[gaps, len(t) - 1]
    bursts = sorted([(s, ee) for s, ee in zip(starts, ends) if ee - s + 1 >= min_pkts], key=lambda x: -(x[1] - x[0]))
    L, S = g["Length"].to_numpy(), g["Source"].to_numpy()
    if bursts:
        s, ee = bursts[min(burst_index, len(bursts) - 1)]
        sl = slice(s, ee + 1)
        return t[sl] - t[s], L[sl], S[sl]
    # sparse attack class: concatenate all bursts, collapsing inter-burst gaps to 1 s
    tt, off, prev_end = [], 0.0, None
    for s, ee in zip(starts, ends):
        seg = t[s:ee + 1] - t[s]
        if prev_end is not None:
            off = prev_end + 1.0
        tt.append(seg + off)
        prev_end = off + seg[-1]
    return np.concatenate(tt), L, S


def mitbih_records() -> dict:
    """All MIT-BIH records prepared by hsfa.dataprep (signals int16 (650000, 2), beat indices)."""
    d = os.path.join(DATA, "mitbih")
    out = {}
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.endswith("_sig.npy"):
            rec = f[:-8]
            out[rec] = (np.load(os.path.join(d, f), mmap_mode="r"), np.load(os.path.join(d, f"{rec}_beats.npy")))
    if not out:
        raise FileNotFoundError("MIT-BIH records not prepared; run hsfa.dataprep.acquire first")
    return out


@lru_cache(maxsize=1)
def ecg_packet_sizes(window_s: float = 0.25) -> np.ndarray:
    """Compressed sizes (delta + zlib) of real 2-lead MIT-BIH windows, pooled over all records."""
    n = int(360 * window_s)
    sizes = []
    for rec, (sig, _) in mitbih_records().items():
        sig = np.asarray(sig)
        for i in range(0, len(sig) - n, n):
            w = sig[i:i + n].astype(np.int16)
            d = np.diff(w, axis=0, prepend=w[:1]).astype(np.int16)
            sizes.append(len(zlib.compress(d.tobytes(), 6)))
    return np.array(sizes)


def ecg_windows_1s(max_per_record: int = 200):
    """Real 1-s MLII windows (delta + zlib) used by the prototype devices."""
    out = []
    for rec, (sig, _) in mitbih_records().items():
        x = np.asarray(sig[:, 0])
        for i in range(0, min(len(x) - 360, 360 * max_per_record), 360):
            w = x[i:i + 360].astype(np.int16)
            out.append(zlib.compress(np.diff(w, prepend=w[:1]).astype(np.int16).tobytes(), 6))
    return out