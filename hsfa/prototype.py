"""Networked HSFA-ES prototype: device emulator, edge fog (T1), aggregation fog (T2), core fog (T3)
and cloud run as separate OS processes exchanging length-prefixed frames over TCP.

All protocol operations are real (DHKEM(X25519) admission, AES-256-GCM epoch-keyed readings,
Ed25519 signed alerts, fog-to-fog handshakes (certified Ed25519 + ephemeral
DHKEM(X25519)) that key the AEAD hops, signed revocation). The edge also decompresses the
real MIT-BIH ECG window carried in each reading and runs QRS detection on it.

Link emulation: the hospital WAN (T3 -> cloud) is emulated by delaying frames by the
propagation + serialisation time (asyncio timers, ~1 ms granularity). Sub-millisecond Wi-Fi
and LAN delays are added to the recorded timestamps (shared-channel Lindley model) instead
of sleeping, to avoid timer-granularity artefacts. CPU, memory and queueing are real.

Usage: python -m hsfa.prototype --devices 100 --duration 60 --out results/proto_100.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import os
import resource
import struct
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hsfa import crypto as C  # noqa: E402
from hsfa.core import (ADM_REQ, DATA, HDR, CoreFog, Device, EdgeFog, F2FInitiator, F2FResponder,  # noqa: E402
                       FogIdentity, FogTA, Hop)
from hsfa.datasets import benign_stream, ecg_windows_1s, to_reading  # noqa: E402

FR = struct.Struct(">I")
WIFI_BPS, WIFI_FRAME, WIFI_PROP = 50e6, 60e-6, 0.5e-3
LAN_PROP, WAN_PROP, WAN_BPS = 0.2e-3, 20e-3, 100e6


async def send(w, b: bytes):
    w.write(FR.pack(len(b)) + b)
    await w.drain()


async def recv(r) -> bytes:
    h = await r.readexactly(4)
    return await r.readexactly(FR.unpack(h)[0])


async def f2f_connect(host, port, me):
    """Initiator side of the fog-to-fog handshake over a fresh TCP connection."""
    r, w = await asyncio.open_connection(host, port)
    t0, c0 = time.perf_counter(), time.thread_time()
    ini = F2FInitiator(me)
    await send(w, ini.start())
    m2 = await recv(r)
    f = ini.finish(m2)
    assert f is not None, "fog-to-fog handshake: responder not authentic"
    m3, hop = f
    await send(w, m3)
    ok = await recv(r)
    assert ok == b"F2FOK", "fog-to-fog handshake rejected by the responder"
    return r, w, hop, {"f2f_ms": (time.perf_counter() - t0) * 1e3, "f2f_cpu_ms_ini": (time.thread_time() - c0) * 1e3}


async def f2f_accept(r, w, rsp, hs_log):
    """Responder side: returns the keyed Hop, or None if the initiator is not authentic."""
    c0 = time.thread_time()
    m1 = await recv(r)
    res = rsp.respond(m1)
    if res is None:
        w.close(); return None
    h, m2 = res
    await send(w, m2)
    m3 = await recv(r)
    g = rsp.finish(h, m3)
    if g is None:
        w.close(); return None
    await send(w, b"F2FOK")
    hs_log.append((time.thread_time() - c0) * 1e3)
    return g[2]


def ecg_windows():
    return ecg_windows_1s()


def proc_stats():
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return {"cpu_s": ru.ru_utime + ru.ru_stime, "maxrss_kb": ru.ru_maxrss}


# ============================================================================ cloud
async def cloud_main(port, ready, out_q, me):
    log = {"alerts": 0, "summaries": 0, "bytes": 0}
    rsp, hs = F2FResponder(me), []

    async def handle(r, w):
        hop = await f2f_accept(r, w, rsp, hs)
        if hop is None:
            return
        try:
            while True:
                m = await recv(r)
                log["bytes"] += len(m) + 4
                body = hop.open(m)
                if body[0] == 0x21:
                    log["alerts"] += 1
                else:
                    log["summaries"] += 1
        except (asyncio.IncompleteReadError, ConnectionResetError):
            pass
    srv = await asyncio.start_server(handle, "127.0.0.1", port)
    ready.set()
    async with srv:
        await asyncio.sleep(1e9)


# ============================================================================ T3 (core fog)
async def t3_main(port, cloud_port, ready, out_q, edge_pk, dur, me):
    core = CoreFog()
    core.edge_pks[b"EDGE0001"] = edge_pk
    rsp, hs = F2FResponder(me), []
    rc, wc, hop_cloud, hs_up = await f2f_connect("127.0.0.1", cloud_port, me)
    lat, wan_bytes = [], [0]
    wan_free = [0.0]

    async def to_cloud(body):
        m = hop_cloud.seal(body)
        now = time.perf_counter()
        st = max(now, wan_free[0])
        wan_free[0] = st + (len(m) + 58) * 8 / WAN_BPS
        await asyncio.sleep(wan_free[0] - now + WAN_PROP)
        wan_bytes[0] += len(m) + 58
        await send(wc, m)

    leaves = []

    async def merkle_roots():
        # once a minute: Ed25519 signature over the Merkle root of the minimised alert records sent to the cloud
        while True:
            await asyncio.sleep(60)
            lv = leaves[:] or [C.sha256(b"")]
            leaves.clear()
            while len(lv) > 1:
                lv = [C.sha256(lv[i] + lv[min(i + 1, len(lv) - 1)]) for i in range(0, len(lv), 2)]
            await to_cloud(bytes([0x31]) + lv[0] + C.sig_sign(core.sig_sk, lv[0]))

    async def handle(r, w):
        hop_in = await f2f_accept(r, w, rsp, hs)
        if hop_in is None:
            return
        try:
            while True:
                m = await recv(r)
                body = hop_in.open(m)
                if body[0] == 0x21:
                    t_gen = struct.unpack_from(">Q", body, 1 + 8 + 8 + 1)[0] / 1e6
                    ok = core.verify_alert(body)
                    lat.append((time.time() - t_gen, ok))
                    rec = body[:-C.SIG_LEN]          # minimised record: no signature, no ECG context
                    leaves.append(C.sha256(rec))
                    asyncio.ensure_future(to_cloud(rec))
                    continue
                asyncio.ensure_future(to_cloud(body))
        except (asyncio.IncompleteReadError, ConnectionResetError):
            pass
    asyncio.ensure_future(merkle_roots())
    srv = await asyncio.start_server(handle, "127.0.0.1", port)
    ready.set()
    await asyncio.sleep(dur + 8)
    out_q.put(("t3", {"alert_lat_s": [x for x, _ in lat], "alert_ok": sum(1 for _, o in lat if o),
                      "wan_bytes": wan_bytes[0], **proc_stats(), "rev_pk": core.sig_pk.hex(),
                      "f2f_up": hs_up, "f2f_resp_cpu_ms": hs}))


# ============================================================================ T2 (aggregation fog)
async def t2_main(port, t3_port, ready, out_q, dur, me):
    rsp, hs = F2FResponder(me), []
    r3, w3, hop_up, hs_up = await f2f_connect("127.0.0.1", t3_port, me)
    stats = {"urgent_readings": 0, "alerts": 0, "summaries": 0, "lan_bytes": 0}
    stream_lat = []

    async def handle(r, w):
        hop_in = await f2f_accept(r, w, rsp, hs)
        if hop_in is None:
            return
        try:
            while True:
                m = await recv(r)
                stats["lan_bytes"] += len(m) + 4 + 58
                body = hop_in.open(m)
                if body[0] == 0x22:             # escalated reading delivered to the ward station
                    stats["urgent_readings"] += 1
                    stream_lat.append(time.time() - struct.unpack_from(">Q", body, 1)[0] / 1e6)
                    continue
                stats["alerts" if body[0] == 0x21 else "summaries"] += 1
                await send(w3, hop_up.seal(body))
        except (asyncio.IncompleteReadError, ConnectionResetError):
            pass
    srv = await asyncio.start_server(handle, "127.0.0.1", port)
    ready.set()
    await asyncio.sleep(dur + 8)
    out_q.put(("t2", {**stats, "stream_lat_s": stream_lat, **proc_stats(), "f2f_up": hs_up, "f2f_resp_cpu_ms": hs}))


# ============================================================================ edge fog (T1)
async def edge_main(port, t2_port, ready, out_q, edge_state, dur, n_dev, me):
    from hsfa.calibrate import StreamPT
    edge: EdgeFog = edge_state
    edge.guard.pol.dev_rate, edge.guard.pol.dev_burst = 8.0, 16.0
    edge.guard.pol.ingress_rate, edge.guard.pol.ingress_burst = 256.0, 512.0
    edge.guard.pol.session_rate, edge.guard.pol.session_burst = 8.0, 16.0
    r2, w2, hop, hs_up = await f2f_connect("127.0.0.1", t2_port, me)
    lat, proc, alarm_lat, cpu = [], [], [], []
    chan_free = [0.0]
    wifi_bytes = [0]
    counters = {"ecg_beats": 0, "alerts": 0, "urgent_fwd": 0}
    ecg_buf = {}

    def wifi_delay(nbytes, t_send):
        st = max(t_send, chan_free[0])
        chan_free[0] = st + nbytes * 8 / WIFI_BPS + WIFI_FRAME
        return chan_free[0] + WIFI_PROP - t_send

    async def summaries():
        while True:
            await asyncio.sleep(60)
            body = bytes([0x20]) + edge.make_summary()
            await send(w2, hop.seal(body))

    async def handle(r, w):
        try:
            while True:
                m = await recv(r)
                t_rx = time.time()
                wifi_bytes[0] += len(m) + 90
                if m[0] == ADM_REQ:
                    ack = edge.handle_admission(m, src=("adm", m[1:9]), t=t_rx)
                    if ack:
                        await send(w, ack)
                    continue
                c0 = time.perf_counter()
                tc0 = time.thread_time()
                _, pid, ep, seq, t_us = HDR.unpack_from(m)
                verdict, v, lvl = edge.handle_data(m, pid, t_rx)
                if verdict == "ok":
                    st = edge.dev[pid]
                    # ECG window travels inside the AEAD payload after the 32-byte reading
                    if st.extra:
                        x = np.frombuffer(zlib.decompress(st.extra), dtype=np.int16).cumsum().astype(float)
                        sp = ecg_buf.get(pid)
                        if sp is None:
                            sp = ecg_buf[pid] = StreamPT()
                        counters["ecg_beats"] += len(sp.push(x))
                    proc.append(time.perf_counter() - c0)
                    cpu.append(time.thread_time() - tc0)
                    t_dec = time.time()
                    t_gen = t_us / 1e6
                    em = wifi_delay(len(m) + 90, t_gen)
                    if lvl is not None:
                        counters["alerts"] += 1
                        alarm_lat.append(t_dec - t_rx + em + WIFI_PROP + (64 + 90) * 8 / WIFI_BPS + WIFI_FRAME)
                        al = edge.make_alert(pid, v, lvl, t_us)
                        await send(w2, hop.seal(al))
                    elif st.esc.active >= 2:
                        counters["urgent_fwd"] += 1
                        await send(w2, hop.seal(bytes([0x22]) + struct.pack(">Q", t_us) + m[HDR.size:HDR.size + 48]))
                    lat.append(t_dec - t_rx + em)
        except (asyncio.IncompleteReadError, ConnectionResetError):
            pass
    asyncio.ensure_future(summaries())
    srv = await asyncio.start_server(handle, "127.0.0.1", port)
    ready.set()
    await asyncio.sleep(dur + 6)
    out_q.put(("edge", {"lat_s": lat, "proc_s": proc, "cpu_s_per_reading": cpu, "alarm_lat_s": alarm_lat, "stats": edge.stats,
                        "wifi_bytes": wifi_bytes[0], **counters, **proc_stats(), "f2f_up": hs_up}))


# ============================================================================ device emulator
async def devices_main(edge_port, out_q, devs, dur, seed):
    rng = np.random.default_rng(seed)
    bio, _ = benign_stream()
    ecg = ecg_windows()
    adm_lat, sent = [], [0]

    async def one(d: Device, i):
        r, w = await asyncio.open_connection("127.0.0.1", edge_port)
        await asyncio.sleep(rng.random() * 2.0)
        t0 = time.perf_counter()
        await send(w, d.admission_request())
        ack = await recv(r)
        assert d.admission_finish(ack)
        adm_lat.append(time.perf_counter() - t0)
        off = int(rng.integers(0, len(bio)))
        has_ecg = rng.random() < 0.6
        start = time.time() + rng.random()
        k = 0
        while time.time() < start + dur:
            v = to_reading(bio[(off + k) % len(bio)])
            m = d.seal(v, extra=ecg[(off + k) % len(ecg)] if has_ecg else b"")
            await send(w, m)
            sent[0] += 1
            k += 1
            await asyncio.sleep(max(0.0, start + k - time.time()))
        w.close()
    await asyncio.gather(*(one(d, i) for i, d in enumerate(devs)))
    out_q.put(("dev", {"adm_lat_s": adm_lat, "sent": sent[0], **proc_stats()}))


def _run(fn, *a):
    asyncio.run(fn(*a))


def run_prototype(n_dev=100, dur=60, seed=1, base_port=47000):
    ctx = mp.get_context("fork")
    out_q = ctx.Queue()
    ev = [ctx.Event() for _ in range(4)]
    edge = EdgeFog(b"EDGE0001")
    devs = []
    for i in range(n_dev):
        pid, kd = struct.pack(">Q", i + 1), C.rand(32)
        edge.register(pid, kd)
        devs.append(Device(pid, kd, edge.ek))
    ta = FogTA()                                  # registration authority certifies every fog node
    id_cloud, id_t3 = FogIdentity(ta, b"CLOUD001", 4), FogIdentity(ta, b"CORE0001", 3)
    id_t2, id_e = FogIdentity(ta, b"AGG00001", 2), FogIdentity(ta, b"EDGE0001", 1, keys=(edge.sig_pk, edge.sig_sk))
    pc, p3, p2, pe = base_port, base_port + 1, base_port + 2, base_port + 3
    procs = [ctx.Process(target=_run, args=(cloud_main, pc, ev[0], out_q, id_cloud)),
             ctx.Process(target=_run, args=(t3_main, p3, pc, ev[1], out_q, edge.sig_pk, dur, id_t3)),
             ctx.Process(target=_run, args=(t2_main, p2, p3, ev[2], out_q, dur, id_t2)),
             ctx.Process(target=_run, args=(edge_main, pe, p2, ev[3], out_q, edge, dur, n_dev, id_e))]
    procs[0].start(); ev[0].wait()
    procs[1].start(); ev[1].wait()
    procs[2].start(); ev[2].wait()
    procs[3].start(); ev[3].wait()
    pd = ctx.Process(target=_run, args=(devices_main, pe, out_q, devs, dur, seed))
    t0 = time.time()
    pd.start()
    res = {}
    for _ in range(4):
        k, v = out_q.get(timeout=dur + 60)
        res[k] = v
    for p in procs + [pd]:
        p.terminate()
    res["wall_s"] = time.time() - t0
    res["n_dev"], res["dur"] = n_dev, dur
    return res


def summarize(res):
    e, t3 = res["edge"], res["t3"]
    lat = np.array(e["lat_s"]) * 1e3
    dur = res["dur"]
    sent = res["dev"]["sent"]
    acc = e["stats"]["accepted"]
    return {
        "devices": res["n_dev"], "readings_sent": sent, "readings_accepted": acc,
        "loss_rate": 1 - acc / max(1, sent),
        "edge_latency_ms_mean": float(lat.mean()), "edge_latency_ms_p95": float(np.percentile(lat, 95)),
        "edge_proc_us_median": float(np.median(e["proc_s"]) * 1e6),
        "edge_proc_us_mean": float(np.mean(e["proc_s"]) * 1e6),
        "edge_proc_us_p95": float(np.percentile(e["proc_s"], 95) * 1e6),
        "edge_cpu_us_median": float(np.median(e["cpu_s_per_reading"]) * 1e6),
        "edge_cpu_us_mean": float(np.mean(e["cpu_s_per_reading"]) * 1e6),
        "alerts": e["alerts"], "alert_t3_ms_mean": float(np.mean(t3["alert_lat_s"]) * 1e3) if t3["alert_lat_s"] else None,
        "alert_t3_ms_p95": float(np.percentile(t3["alert_lat_s"], 95) * 1e3) if t3["alert_lat_s"] else None,
        "alerts_verified": t3["alert_ok"],
        "admission_ms_mean": float(np.mean(res["dev"]["adm_lat_s"]) * 1e3),
        "edge_cpu_pct": 100 * e["cpu_s"] / (dur + 6), "t2_cpu_pct": 100 * res["t2"]["cpu_s"] / (dur + 8),
        "t3_cpu_pct": 100 * t3["cpu_s"] / (dur + 8), "edge_rss_MB": e["maxrss_kb"] / 1024,
        "t2_rss_MB": res["t2"]["maxrss_kb"] / 1024, "t3_rss_MB": t3["maxrss_kb"] / 1024,
        "wifi_kbps": e["wifi_bytes"] * 8 / dur / 1e3, "lan_kbps": res["t2"]["lan_bytes"] * 8 / dur / 1e3,
        "wan_kbps": t3["wan_bytes"] * 8 / dur / 1e3, "edge_stats": e["stats"],
        "f2f_sessions": 3, "f2f_ok": int(len(t3["f2f_resp_cpu_ms"]) == 1 and len(res["t2"]["f2f_resp_cpu_ms"]) == 1),
        "f2f_ms_mean": float(np.mean([e["f2f_up"]["f2f_ms"], res["t2"]["f2f_up"]["f2f_ms"], t3["f2f_up"]["f2f_ms"]])),
        "f2f_ini_cpu_ms_mean": float(np.mean([e["f2f_up"]["f2f_cpu_ms_ini"], res["t2"]["f2f_up"]["f2f_cpu_ms_ini"],
                                              t3["f2f_up"]["f2f_cpu_ms_ini"]])),
        "f2f_resp_cpu_ms_mean": float(np.mean(t3["f2f_resp_cpu_ms"] + res["t2"]["f2f_resp_cpu_ms"])),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", type=int, default=100)
    ap.add_argument("--duration", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = run_prototype(a.devices, a.duration, a.seed, base_port=47000 + 10 * (a.devices % 50))
    s = summarize(r)
    print(json.dumps(s, indent=1))
    if a.out:
        json.dump({"summary": s, "raw": {k: v for k, v in r.items() if k != "edge"},
                   "edge_lat_ms": (np.array(r["edge"]["lat_s"]) * 1e3).round(4).tolist()}, open(a.out, "w"))