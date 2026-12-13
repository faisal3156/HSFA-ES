"""Measure the real per-operation costs of HSFA-ES and of the compared schemes on this host.

Each entry is a list of wall-clock samples (microseconds) of the *actual* code path
(e.g. the full EdgeFog.handle_data including AEAD, replay check, plausibility, NEWS2 and
trust update). The simulator samples service times from these empirical distributions.
"""
from __future__ import annotations

import json
import os
import platform
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hsfa import crypto as C  # noqa: E402
from hsfa.logic import TokenBucket  # noqa: E402
from hsfa.core import CoreFog, Device, EdgeFog, Hop, HDR, READING  # noqa: E402
from hsfa.datasets import benign_stream, to_reading  # noqa: E402
from hsfa.logic import Escalator, ForwardingPolicy, PlausibilityChecker  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "calib.json")


def timeit(fn, n, warm=20):
    for _ in range(warm):
        fn()
    xs = np.empty(n)
    for i in range(n):
        t = time.perf_counter_ns()
        fn()
        xs[i] = (time.perf_counter_ns() - t) / 1e3
    return xs


def main(n=3000):
    res, sizes = {}, {}
    bio, _ = benign_stream()
    R = [to_reading(r) for r in bio[:5000]]

    # ---------------------------------------------------------------- HSFA-ES
    edge = EdgeFog(b"EDGE0001")
    devs = []
    for i in range(64):
        pid, kd = struct.pack(">Q", i + 1), C.rand(32)
        edge.register(pid, kd)
        d = Device(pid, kd, edge.ek)
        d.ingress = i
        t = time.time()
        ack = edge.handle_admission(d.admission_request(int(t * 1e6)), src=i, t=t)
        assert d.admission_finish(ack)
        devs.append(d)
    edge.guard.pol.dev_rate = 1e9  # do not rate-limit the benchmark itself
    edge.guard.pol.dev_burst = 1e9
    edge.guard.pol.ingress_rate = edge.guard.pol.ingress_burst = 1e9
    edge.guard.pol.session_rate = edge.guard.pol.session_burst = 1e9
    edge.guard.buckets.clear()

    # device-side admission request (DHKEM(X25519) encaps + HMAC) and edge-side admission
    d0 = Device(b"\x00" * 7 + b"\xff", C.rand(32), edge.ek)
    d0.ingress = "adm"
    edge.register(d0.pid, d0.kd)
    res["dev_adm_req"] = timeit(lambda: d0.admission_request(), 1000)
    reqs = []
    for i in range(1200):
        reqs.append(d0.admission_request(int(time.time() * 1e6)))
    it = iter(reqs)
    edge.guard.pol.unauth_rate = edge.guard.pol.unauth_burst = 1e9
    edge.guard.pol.ward_unauth_rate = edge.guard.pol.ward_unauth_burst = 1e18   # benchmark the crypto path, not the budget
    edge.guard.ward = TokenBucket(1e18, 1e18, 0.0)
    res["edge_adm"] = timeit(lambda: edge.handle_admission(next(it), src="adm", t=time.time()), 1000, warm=10)
    sizes["adm_req"] = len(reqs[0])
    sizes["adm_ack"] = 1 + 16 + 32

    # device-side seal of one reading (padded to the WUSTL report size)
    k = [0]

    def dev_seal():
        d = devs[k[0] % 64]
        k[0] += 1
        return d.seal(R[k[0] % len(R)], pad_to=0)
    res["dev_seal"] = timeit(dev_seal, n)
    msgs = []
    for j in range(n + 50):
        d = devs[j % 64]
        msgs.append((d.seal(R[j % len(R)], int(time.time() * 1e6)), j % 64))
    sizes["data"] = len(msgs[0][0])
    it2 = iter(msgs)

    def edge_data():
        m, s = next(it2)
        return edge.handle_data(m, s, time.time())
    res["edge_data"] = timeit(edge_data, n, warm=10)
    assert edge.stats["tag_fail"] == 0, edge.stats

    # rejection costs (pre-crypto filters)
    fake = msgs[0][0][:1] + b"\x99" * 8 + msgs[0][0][9:]
    res["edge_reject_nosession"] = timeit(lambda: edge.handle_data(fake, "x", time.time()), n)
    bad = bytearray(msgs[5][0])
    bad[-1] ^= 1
    res["edge_reject_tag"] = timeit(lambda: edge.handle_data(bytes(bad), 5 % 64, time.time()), 500)
    edge.trust.t.clear()
    edge.guard.blocked["flood"] = 0.0
    edge.guard.until["flood"] = float("inf")
    res["edge_reject_blocked"] = timeit(lambda: edge.guard.admit("flood", time.time(), False), n)

    # self-healing re-key (device: DHKEM(X25519) encaps + HMAC; edge: HMAC + decaps + HKDF) and attestation
    dh = devs[1]
    res["dev_heal_req"] = timeit(lambda: dh.heal_request(), 500)
    heal_pairs = []
    for j in range(260):
        dd = Device(struct.pack(">Q", 9000 + j), C.rand(32), edge.ek)
        dd.ingress = ("h", j)
        edge.register(dd.pid, dd.kd)
        tt = time.time()
        assert dd.admission_finish(edge.handle_admission(dd.admission_request(int(tt * 1e6)), src=("h", j), t=tt))
        heal_pairs.append((dd, dd.heal_request(int(time.time() * 1e6))))
    ith = iter(heal_pairs)
    res["edge_heal"] = timeit(lambda: (lambda p: edge.handle_heal(p[1], p[0].ingress, time.time()))(next(ith)), 250, warm=5)
    sizes["heal_req"] = len(heal_pairs[0][1])
    # authenticated rebinding (roaming): device HMAC under K_e; edge freshness + HMAC + binding update
    rb_pairs = []
    for j in range(260):
        dd = Device(struct.pack(">Q", 20000 + j), C.rand(32), edge.ek)
        dd.ingress = ("r", j)
        edge.register(dd.pid, dd.kd)
        tt = time.time()
        assert dd.admission_finish(edge.handle_admission(dd.admission_request(int(tt * 1e6)), src=("r", j), t=tt))
        rb_pairs.append((dd, dd.rebind_request(("r2", j), int(time.time() * 1e6))))
    res["dev_rebind"] = timeit(lambda: rb_pairs[0][0].rebind_request(("r3", 0)), 500)
    itr = iter(rb_pairs)
    res["edge_rebind"] = timeit(lambda: (lambda p: edge.handle_rebind(p[1], p[0].ingress, time.time()))(next(itr)), 250, warm=5)
    sizes["rebind"] = len(rb_pairs[0][1])
    da = Device(b"A" * 8, C.rand(32), edge.ek, kt3=C.rand(32))
    da.k_e, da.epoch, da.seq = C.rand(32), 0, 0
    res["dev_seal_attest"] = timeit(lambda: da.seal(R[0], int(time.time() * 1e6)), n)
    att = da.attest()
    sizes["attest"] = len(att)
    core_a = CoreFog(); core_a.register_device(da.pid, da.kt3)
    wctr = [10 ** 6]

    def core_att():
        da.att_w = wctr[0]; wctr[0] += 1
        return core_a.handle_attest(da.attest(), time.time())
    res["core_attest"] = timeit(core_att, 1000)

    # alerts, summaries, F2F hops, revocation
    v = R[0]
    res["edge_alert_sign"] = timeit(lambda: edge.make_alert(b"P" * 8, v, 3, 1), 1000)
    alert = edge.make_alert(b"P" * 8, v, 3, 1)
    sizes["alert"] = len(alert)
    core = CoreFog()
    core.edge_pks[edge.id] = edge.sig_pk
    res["core_alert_verify"] = timeit(lambda: core.verify_alert(alert), 1000)
    hop = Hop()
    res["hop_seal_alert"] = timeit(lambda: hop.seal(alert), n)
    sa = hop.seal(alert)
    res["hop_open_alert"] = timeit(lambda: hop.open(sa, check_replay=False), n)
    summ = b"".join(struct.pack(">8s12f", struct.pack(">Q", i), *([70.0] * 12)) for i in range(50))
    _e = EdgeFog(b"EDGE0003")
    for j in range(10):
        _e.summaries[struct.pack(">Q", j)] = [R[(j + i) % len(R)] for i in range(60)]
    sizes["summary_per_device"] = len(_e.make_summary()) // 10
    res["hop_seal_summary50"] = timeit(lambda: hop.seal(summ), n)
    rv = core.revocation([b"R" * 8])
    sizes["revocation_1"] = len(rv)
    res["core_rev_sign"] = timeit(lambda: core.revocation([b"R" * 8]), 500)
    e2 = EdgeFog(b"EDGE0002")

    def apply():
        e2.rev_version = 0
        return e2.apply_revocation(rv, core.sig_pk)
    res["edge_rev_verify"] = timeit(apply, 500)

    # ---------------------------------------------------------------- classical / baseline primitives
    key = C.rand(32)
    aead = C.AEAD(key)
    pt = struct.pack(">8f", *([70.0] * 8))
    nn = C.rand(12)
    ctx = aead.seal(nn, pt, b"hdr")
    pol, pl = ForwardingPolicy(), PlausibilityChecker()
    esc = Escalator(pol)

    def logic_only():
        x = R[k[0] % len(R)]
        k[0] += 1
        pl.check(x, x)
        esc.step(x)
    res["logic_only"] = timeit(logic_only, n)

    # complete per-reading receive path of a non-HSFA collector (same code conventions as the edge)
    from hsfa.core import CloudReceiver
    cr = CloudReceiver()
    cdevs = []
    for j in range(64):
        dj = Device(struct.pack(">Q", 7000 + j), C.rand(32), edge.ek)
        dj.k_e, dj.epoch, dj.seq = C.rand(32), 0, 0
        cr.add_session(dj.pid, dj.k_e)
        cdevs.append(dj)
    cframes = [cdevs[j % 64].seal(R[j % len(R)]) for j in range(n + 200)]
    ci = iter(cframes)
    res["cloud_data"] = timeit(lambda: cr.handle(next(ci)), n)
    # generic receive/parse/store work that any collector performs, added to the baselines' crypto ops
    rframe = cframes[0]
    rpt = struct.pack(">8f", *([70.0] * 8))
    rstore = {}

    def rx_parse_store():
        typ, pid, ep, sq, tu = HDR.unpack_from(rframe)
        hr, pr, spo2, rr, sbp, dia, temp, stv = READING.unpack_from(rpt)
        v = dict(hr=hr, pr=pr, spo2=spo2, rr=rr, sbp=sbp, dia=dia, temp=temp, st=stv)
        lst = rstore.setdefault(pid, [])
        lst.append(v)
        if len(lst) > 120:
            del lst[:60]
    res["rx_parse_store"] = timeit(rx_parse_store, n)
    res["aead_open"] = timeit(lambda: aead.open(nn, ctx, b"hdr"), n)
    res["aead_seal"] = timeit(lambda: aead.seal(nn, pt, b"hdr"), n)
    res["sha256_500B"] = timeit(lambda: C.sha256(b"x" * 500), n)
    res["hmac"] = timeit(lambda: C.hmac256(key, b"x" * 64), n)
    res["hkdf"] = timeit(lambda: C.hkdf(key, b"info"), n)

    # TLS 1.3 style (ECDHE X25519 + ECDSA P-256) handshake costs
    epk, esk = C.ecdsa_keygen()
    xpk, xsk = C.x25519_keygen()
    msg = b"transcript" * 10
    sg = C.ecdsa_sign(esk, msg)
    res["x25519_keygen"] = timeit(lambda: C.x25519_keygen(), 1000)
    res["x25519_shared"] = timeit(lambda: C.x25519_shared(xsk, xpk), 1000)
    res["ecdsa_sign"] = timeit(lambda: C.ecdsa_sign(esk, msg), 1000)
    res["ecdsa_verify"] = timeit(lambda: C.ecdsa_verify(epk, msg, sg), 1000)
    # RSA-2048 (Islam et al., Kaur et al.)
    rpk, rsk = C.rsa_keygen()
    rs = C.rsa_sign(rsk, msg)
    rc = C.rsa_encrypt(rpk, key)
    res["rsa_sign"] = timeit(lambda: C.rsa_sign(rsk, msg), 300)
    res["rsa_verify"] = timeit(lambda: C.rsa_verify(rpk, msg, rs), 1000)
    res["rsa_encrypt"] = timeit(lambda: C.rsa_encrypt(rpk, key), 1000)
    res["rsa_decrypt"] = timeit(lambda: C.rsa_decrypt(rsk, rc), 300)
    # Ed25519 and DHKEM(X25519) (HSFA-ES public-key primitives)
    spk, ssk = C.sig_keygen()
    ds = C.sig_sign(ssk, msg)
    res["ed25519_sign"] = timeit(lambda: C.sig_sign(ssk, msg), 1000)
    res["ed25519_verify"] = timeit(lambda: C.sig_verify(spk, msg, ds), 1000)
    res["ed25519_keygen"] = timeit(lambda: C.sig_keygen(), 300)
    kpk, ksk = C.kem_keygen()
    kct, _ = C.kem_encaps(kpk)
    res["dhkem_keygen"] = timeit(lambda: C.kem_keygen(), 1000)
    res["dhkem_encaps"] = timeit(lambda: C.kem_encaps(kpk), 1000)
    res["dhkem_decaps"] = timeit(lambda: C.kem_decaps(ksk, kct), 1000)
    sizes.update(ed25519_sig=C.SIG_LEN, ed25519_pk=C.SIG_PK, dhkem_pk=C.KEM_PK, dhkem_ct=C.KEM_CT,
                 rsa_sig=256, ecdsa_sig=72, x25519_pk=32)
    # ---------------------------------------------------------------- fog-to-fog authentication (authenticated)
    from hsfa.core import FogTA, FogIdentity, F2FInitiator, F2FResponder, f2f_handshake, CERT_LEN
    fta = FogTA()
    fa, fb = FogIdentity(fta, b"EDGE0001", 1), FogIdentity(fta, b"AGG00001", 2)
    res["f2f_handshake_total"] = timeit(lambda: f2f_handshake(F2FInitiator(fa), F2FResponder(fb)), 300, warm=10)
    ti, tr = np.empty(300), np.empty(300)
    for i in range(310):
        ini, rsp = F2FInitiator(fa), F2FResponder(fb)
        a0 = time.perf_counter_ns(); m1 = ini.start(); a1 = time.perf_counter_ns()
        h, m2 = rsp.respond(m1); a2 = time.perf_counter_ns()
        m3, _hop = ini.finish(m2); a3 = time.perf_counter_ns()
        assert rsp.finish(h, m3) is not None; a4 = time.perf_counter_ns()
        if i >= 10:
            ti[i - 10] = ((a1 - a0) + (a3 - a2)) / 1e3
            tr[i - 10] = ((a2 - a1) + (a4 - a3)) / 1e3
    res["f2f_initiator"], res["f2f_responder"] = ti, tr
    sizes.update(f2f_M1=len(m1), f2f_M2=len(m2), f2f_M3=len(m3), f2f_cert=CERT_LEN)

    # classical counterpart of the same three-message protocol (X25519 ephemeral + ECDSA P-256 certificates)
    ta_pk, ta_sk = C.ecdsa_keygen()
    ida_pk, ida_sk = C.ecdsa_keygen(); idb_pk, idb_sk = C.ecdsa_keygen()
    cert_a = b"FCRT" + b"EDGE0001" + C.ecdsa_sign(ta_sk, b"EDGE0001")
    cert_b = b"FCRT" + b"AGG00001" + C.ecdsa_sign(ta_sk, b"AGG00001")

    def classical_f2f():
        x_pk, x_sk = C.x25519_keygen(); n_i = C.rand(16)                       # M1
        assert C.ecdsa_verify(ta_pk, b"EDGE0001", cert_a[12:])                  # R: check cert_I
        y_pk, y_sk = C.x25519_keygen(); ss_r = C.x25519_shared(y_sk, x_pk)       # R: "encapsulate"
        th = C.sha256(cert_a + n_i + cert_b + C.rand(16))
        k = C.hkdf(ss_r, b"HSFA-F2F" + th, 64)
        sig_r = C.ecdsa_sign(idb_sk, b"R" + th); tag_r = C.hmac256(k[:32], b"R" + th)   # M2
        assert C.ecdsa_verify(ta_pk, b"AGG00001", cert_b[12:])                  # I: check cert_R
        assert C.ecdsa_verify(idb_pk, b"R" + th, sig_r)
        ss_i = C.x25519_shared(x_sk, y_pk); k2 = C.hkdf(ss_i, b"HSFA-F2F" + th, 64)
        assert C.ct_eq(tag_r, C.hmac256(k2[:32], b"R" + th))
        sig_i = C.ecdsa_sign(ida_sk, b"I" + th); tag_i = C.hmac256(k2[:32], b"I" + th)  # M3
        assert C.ecdsa_verify(ida_pk, b"I" + th, sig_i) and C.ct_eq(tag_i, C.hmac256(k[:32], b"I" + th))
    res["f2f_classical_total"] = timeit(classical_f2f, 300, warm=10)
    c_cert = 4 + 8 + 1 + 4 + 65 + 72            # magic, id, tier, expiry, P-256 public key, ECDSA signature
    sizes.update(f2f_cl_cert=c_cert, f2f_cl_M1=4 + c_cert + 32 + 16, f2f_cl_M2=4 + c_cert + 32 + 16 + 72 + 32,
                 f2f_cl_M3=72 + 32)

    # one-class SVM inference (Islam et al. edge anomaly detector), trained on benign WUSTL vitals
    from sklearn.svm import OneClassSVM
    X = np.array([[r["hr"], r["pr"], r["spo2"], r["rr"], r["sbp"], r["dia"]] for r in R[:2000]])
    oc = OneClassSVM(nu=0.05, gamma="scale").fit(X)
    xq = X[:1]
    res["ocsvm_infer"] = timeit(lambda: oc.predict(xq), 1000)
    # Ghani et al. (2025): ECDH SECP224R1 + PBKDF2-HMAC-SHA256 (100k iterations, 16-B salt) per session,
    # AES-256-CFB (16-B IV) + HMAC-SHA256 over the plaintext per record, verified and decrypted at the receiver
    from cryptography.hazmat.primitives.asymmetric import ec as _ec
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    from cryptography.hazmat.primitives import hashes as _h
    ga = _ec.generate_private_key(_ec.SECP224R1()); gb = _ec.generate_private_key(_ec.SECP224R1())
    gbp = gb.public_key()

    def ecdh_p224():
        _ec.generate_private_key(_ec.SECP224R1()).exchange(_ec.ECDH(), gbp)
    res["ecdh_p224"] = timeit(ecdh_p224, 300)
    gsalt = os.urandom(16)
    res["pbkdf2_100k"] = timeit(lambda: PBKDF2HMAC(algorithm=_h.SHA256(), length=32, salt=gsalt, iterations=100000).derive(key), 20, warm=2)
    gkey = os.urandom(32)

    def cfb_hmac_seal():
        iv = os.urandom(16)
        e = Cipher(algorithms.AES(gkey), modes.CFB(iv)).encryptor()
        c = e.update(pt) + e.finalize()
        return iv, c, C.hmac256(gkey, pt)
    g_iv, g_c, g_t = cfb_hmac_seal()

    def cfb_hmac_open():
        d = Cipher(algorithms.AES(gkey), modes.CFB(g_iv)).decryptor()
        m = d.update(g_c) + d.finalize()
        assert C.ct_eq(C.hmac256(gkey, m), g_t)
    res["cfb_hmac_seal"] = timeit(cfb_hmac_seal, n)
    res["cfb_hmac_open"] = timeit(cfb_hmac_open, n)
    # blockchain block (Merkle root over 100 tx hashes + block signature)
    txs = [C.sha256(struct.pack(">I", i)) for i in range(100)]

    def merkle():
        lv = txs
        while len(lv) > 1:
            lv = [C.sha256(lv[i] + lv[min(i + 1, len(lv) - 1)]) for i in range(0, len(lv), 2)]
        return lv[0]
    res["merkle_100"] = timeit(merkle, 1000)

    out = {"host": {"cpu": platform.processor() or "x86_64", "python": sys.version.split()[0],
                    "machine": platform.machine(), "nproc": os.cpu_count()},
           "samples_us": {k: v.round(3).tolist() for k, v in res.items()},
           "summary_us": {k: {"median": float(np.median(v)), "mean": float(v.mean()), "p5": float(np.percentile(v, 5)),
                              "p95": float(np.percentile(v, 95)), "n": int(len(v))} for k, v in res.items()},
           "sizes_B": sizes}
    with open(OUT, "w") as f:
        json.dump(out, f)
    for k, v in out["summary_us"].items():
        print(f"{k:24s} median {v['median']:10.2f} us  p95 {v['p95']:10.2f}")
    print(sizes)





def qrs_detect(x, fs=360):
    """Pan-Tompkins-style QRS detector (band-pass, derivative, squaring, integration, peaks)."""
    from scipy.signal import lfilter, find_peaks
    b, a = [1, 0, 0, 0, 0, 0, -2, 0, 0, 0, 0, 0, 1], [1, -2, 1]
    y = lfilter(b, a, x)
    y = lfilter([-1] + [0] * 15 + [32, -32] + [0] * 14 + [1], [1, -1], y)
    d = np.diff(y, prepend=y[0]) ** 2
    m = np.convolve(d, np.ones(int(0.15 * fs)) / int(0.15 * fs), mode="same")
    pk, _ = find_peaks(m, distance=int(0.25 * fs), height=0.3 * m.max() if m.max() > 0 else None)
    return pk


def pt_detect(x, fs=360):
    """Pan-Tompkins QRS detector (Pan & Tompkins, IEEE TBME 1985) with its adaptive dual thresholds,
    T-wave discrimination and search-back. Causal filtering, so it runs on a stream at the edge."""
    from scipy.signal import butter, lfilter, find_peaks
    x = np.asarray(x, float)
    if len(x) < fs:
        return np.array([], int)
    b, a = butter(1, [5 / (fs / 2), 15 / (fs / 2)], btype="band")
    y = lfilter(b, a, x - x[:fs].mean())
    d = lfilter(np.array([1, 2, 0, -2, -1]) * fs / 8.0, [1], y)
    w = int(0.150 * fs)
    m = lfilter(np.ones(w) / w, [1], d * d)
    cand, _ = find_peaks(m, distance=int(0.2 * fs))
    if len(cand) == 0:
        return cand
    init = m[: 2 * fs]
    spki, npki = 0.25 * init.max(), 0.5 * init.mean()
    qrs, slopes, rr = [], [], []
    ci = 0

    def slope(p):
        lo = max(0, p - w)
        return np.abs(d[lo:p + 1]).max()

    def thr():
        return npki + 0.25 * (spki - npki)
    for p in cand:
        pv = m[p]
        # search-back: no beat for 1.66 x the mean RR -> take the largest candidate above half the threshold
        if len(rr) >= 2 and qrs and p - qrs[-1] > 1.66 * np.mean(rr):
            gap = [q for q in cand[ci:] if qrs[-1] + 0.2 * fs < q < p - 0.2 * fs and m[q] > 0.5 * thr()]
            if gap:
                g = max(gap, key=lambda q: m[q])
                rr.append(g - qrs[-1]); rr = rr[-8:]
                qrs.append(g); slopes.append(slope(g))
                spki = 0.25 * m[g] + 0.75 * spki
        if pv > thr():
            sl = slope(p)
            if qrs and p - qrs[-1] < 0.36 * fs and sl < 0.5 * slopes[-1]:
                npki = 0.125 * pv + 0.875 * npki          # T wave
            else:
                if qrs:
                    rr.append(p - qrs[-1]); rr = rr[-8:]
                qrs.append(p); slopes.append(sl)
                spki = 0.125 * pv + 0.875 * spki
        else:
            npki = 0.125 * pv + 0.875 * npki
        ci = max(0, np.searchsorted(cand, qrs[-1]) if qrs else 0)
    return np.array(qrs, int)


class StreamPT:
    """Streaming (stateful) form of pt_detect for the edge: filter states, adaptive thresholds and a
    short history are kept per device, so each 1-s window is processed once (no re-filtering)."""

    def __init__(self, fs=360):
        from scipy.signal import butter, lfilter_zi
        self.fs = fs
        b, self.a = butter(1, [5 / (fs / 2), 15 / (fs / 2)], btype="band")
        # band-pass and derivative merged into one IIR section (same response as the cascade)
        self.b = np.convolve(b, np.array([1, 2, 0, -2, -1]) * fs / 8.0)
        self.zb = None
        self.w = int(0.150 * fs)
        self.carry = np.zeros(self.w - 1)      # last w-1 squared samples (moving-window integrator)
        self.hist_m = np.zeros(0); self.hist_d = np.zeros(0)
        self.off = 0                     # absolute index of hist_m[0]
        self.n = 0                       # samples consumed
        self.spki = self.npki = None
        self.init_buf = []
        self.qrs, self.slopes, self.rr = [], [], []
        self.last_cand = -10 ** 9
        self.mean0 = None

    def _thr(self):
        return self.npki + 0.25 * (self.spki - self.npki)

    def push(self, x):
        from scipy.signal import lfilter, find_peaks
        fs, w = self.fs, self.w
        x = np.asarray(x, float)
        if self.mean0 is None:
            self.mean0 = float(x.mean())
            self.zb = np.zeros(max(len(self.a), len(self.b)) - 1)
        d, self.zb = lfilter(self.b, self.a, x - self.mean0, zi=self.zb)
        sq = np.concatenate([self.carry, d * d])
        cs = np.cumsum(sq)
        m = (cs[w - 1:] - np.concatenate([[0.0], cs[:-w]])) / w
        self.carry = sq[-(w - 1):]
        self.hist_m = np.concatenate([self.hist_m, m]); self.hist_d = np.concatenate([self.hist_d, d])
        start = self.n
        self.n += len(x)
        if self.spki is None:
            if self.n < 2 * fs:
                return []
            init = self.hist_m[: 2 * fs]
            self.spki, self.npki = 0.25 * init.max(), 0.5 * init.mean()
        # candidates in the settled part (a peak needs 0.2 s on its right to be final)
        lo_abs = max(self.last_cand + 1, self.off)
        hi_abs = self.n - int(0.2 * fs)
        seg = self.hist_m[lo_abs - self.off: hi_abs - self.off]
        cand, _ = find_peaks(np.concatenate([[-np.inf], seg, [-np.inf]]), distance=int(0.2 * fs))
        cand = cand - 1 + lo_abs
        cand = [c for c in cand if c - self.last_cand >= int(0.2 * fs)]
        new = []
        for p in cand:
            pv = self.hist_m[p - self.off]
            if len(self.rr) >= 2 and self.qrs and p - self.qrs[-1] > 1.66 * sum(self.rr) / len(self.rr):
                a0 = max(self.qrs[-1] + int(0.2 * fs), self.off)
                a1 = p - int(0.2 * fs)
                if a1 > a0:
                    segb = self.hist_m[a0 - self.off: a1 - self.off]
                    gpk, _ = find_peaks(segb, distance=int(0.2 * fs))
                    gpk = [g + a0 for g in gpk if segb[g] > 0.5 * self._thr()]
                    if gpk:
                        g = max(gpk, key=lambda q: self.hist_m[q - self.off])
                        self.rr.append(g - self.qrs[-1]); self.rr = self.rr[-8:]
                        self.qrs.append(g); self.slopes.append(self._slope(g)); new.append(g)
                        self.spki = 0.25 * self.hist_m[g - self.off] + 0.75 * self.spki
            if pv > self._thr():
                sl = self._slope(p)
                if self.qrs and p - self.qrs[-1] < 0.36 * fs and sl < 0.5 * self.slopes[-1]:
                    self.npki = 0.125 * pv + 0.875 * self.npki
                else:
                    if self.qrs:
                        self.rr.append(p - self.qrs[-1]); self.rr = self.rr[-8:]
                    self.qrs.append(p); self.slopes.append(sl); new.append(p)
                    self.spki = 0.125 * pv + 0.875 * self.spki
            else:
                self.npki = 0.125 * pv + 0.875 * self.npki
            self.last_cand = p
        # keep ~3 s of history (search-back horizon)
        keep = 3 * fs
        if len(self.hist_m) > keep:
            cut = len(self.hist_m) - keep
            self.hist_m = self.hist_m[cut:]; self.hist_d = self.hist_d[cut:]; self.off += cut
        if len(self.qrs) > 16:
            self.qrs, self.slopes = self.qrs[-16:], self.slopes[-16:]
        return new

    def _slope(self, p):
        lo = max(self.off, p - self.w)
        return float(np.abs(self.hist_d[lo - self.off: p - self.off + 1]).max())


def stream_detect(x, fs=360, chunk=360):
    """Runs StreamPT over a whole record in 1-s chunks (exactly what the edge does)."""
    sp, out = StreamPT(fs), []
    for i in range(0, len(x), chunk):
        out += sp.push(x[i:i + chunk])
    return np.array(sorted(set(out)), int)


def add_ecg_cost(n=2000):
    from hsfa.datasets import mitbih_records
    wins = []
    for rec, (sig, _) in mitbih_records().items():
        x = np.asarray(sig[:, 0]).astype(float)
        # each 1-s window is pushed into the device's streaming Pan-Tompkins detector at the edge
        wins += [(rec, x[i:i + 360]) for i in range(0, 360 * 60, 360)]
    det = {}
    k = [0]

    def f():
        k[0] += 1
        rec, w = wins[k[0] % len(wins)]
        sp = det.get(rec)
        if sp is None:
            sp = det[rec] = StreamPT()
        return sp.push(w)
    xs = timeit(f, n)
    cal = json.load(open(OUT))
    cal["samples_us"]["ecg_qrs"] = xs.round(3).tolist()
    cal["summary_us"]["ecg_qrs"] = {"median": float(np.median(xs)), "mean": float(xs.mean()),
                                    "p5": float(np.percentile(xs, 5)), "p95": float(np.percentile(xs, 95)), "n": n}
    json.dump(cal, open(OUT, "w"))
    print("ecg_qrs median", np.median(xs), "p95", np.percentile(xs, 95))


if __name__ == "__main__":
    main()
    add_ecg_cost()