"""Attack harness against the real HSFA-ES implementation (hsfa.core), driven by the labelled
attack records of WUSTL-EHMS-2020. Every attempt is executed through the real code path."""
from __future__ import annotations

import json
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hsfa import crypto as C  # noqa: E402
from hsfa.logic import TokenBucket  # noqa: E402
from hsfa.core import ATT, HDR, READING, CoreFog, Device, EdgeFog, Hop, ingress_id  # noqa: E402
from hsfa.datasets import benign_stream, to_reading, wustl_arrays  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "attacks.json")


def fresh(n_dev=20, seed=0):
    rng = np.random.default_rng(seed)
    edge = EdgeFog(b"EDGE0001")
    edge.guard.pol.dev_rate = edge.guard.pol.dev_burst = 1e9
    edge.guard.pol.ingress_rate = edge.guard.pol.ingress_burst = 1e9   # tests replay readings faster than 1 Hz
    edge.guard.pol.session_rate = edge.guard.pol.session_burst = 1e9
    devs = []
    t = time.time()
    for i in range(n_dev):
        pid, kd = struct.pack(">Q", i + 1), C.rand(32)
        edge.register(pid, kd)
        d = Device(pid, kd, edge.ek)
        assert d.admission_finish(edge.handle_admission(d.admission_request(int(t * 1e6)), ("adm", pid), t))
        devs.append(d)
    return edge, devs, rng


def main():
    bio, lab, _ = wustl_arrays()
    alt = [to_reading(r) for r in bio[lab == "Data Alteration"]]
    spo = np.nonzero(lab == "Spoofing")[0]
    ben, _ = benign_stream()
    B = [to_reading(r) for r in ben]
    R = {}

    # 1) Replay of captured packets (WUSTL "Spoofing" = eavesdropping on the gateway-server path):
    #    every spoofing record is sent legitimately, captured, and replayed inside and after the window.
    edge, devs, rng = fresh()
    ok = det_in = det_out = 0
    for j, i in enumerate(spo):
        d = devs[j % len(devs)]
        now = time.time()
        m = d.seal(to_reading(bio[i]), int(now * 1e6))
        ok += edge.handle_data(m, d.pid, now)[0] == "ok"
        det_in += edge.handle_data(m, ("atk", 1), now + 0.5)[0] != "ok"         # replay inside the window
        det_out += edge.handle_data(m, ("atk", 1), now + 5.0)[0] != "ok"        # replay after the window
    R["replay_within_window"] = {"attempts": int(len(spo)), "detected": int(det_in),
                                 "attacker_source_blocked": ("atk", 1) in edge.guard.blocked}
    R["replay_after_window"] = {"attempts": int(len(spo)), "detected": int(det_out)}
    R["legit_before_replay"] = {"sent": int(len(spo)), "accepted": int(ok)}
    R["confidentiality"] = {"note": "readings are AES-256-GCM encrypted; an eavesdropper observes only header fields "
                                    "(pseudonym, epoch, sequence, time)", "plaintext_bytes_exposed": 0}

    # 2) In-transit data alteration (WUSTL "Data Alteration" = MITM modifying biometrics on the fly):
    #    the attacker rewrites the reading bytes of a captured ciphertext with the altered values.
    edge, devs, rng = fresh(seed=1)
    det = 0
    for j, v_alt in enumerate(alt):
        d = devs[j % len(devs)]
        now = time.time()
        m = bytearray(d.seal(B[j], int(now * 1e6)))
        orig = READING.pack(B[j]["hr"], B[j]["pr"], B[j]["spo2"], B[j]["rr"], B[j]["sbp"], B[j]["dia"], B[j]["temp"], B[j]["st"])
        new = READING.pack(v_alt["hr"], v_alt["pr"], v_alt["spo2"], v_alt["rr"], v_alt["sbp"], v_alt["dia"], v_alt["temp"], v_alt["st"])
        # CTR-mode malleability attempt: XOR the plaintext difference into the ciphertext
        for k in range(32):
            m[HDR.size + k] ^= orig[k] ^ new[k]
        if bytes(orig) == bytes(new):
            m[HDR.size] ^= 1
        det += edge.handle_data(bytes(m), d.pid, now)[0] == "tag"   # on-path attacker re-uses the device's link
    R["in_transit_alteration"] = {"attempts": len(alt), "detected": int(det),
                                  "devices_quarantined": int(sum(edge.trust.get(x.pid).state in ("quarantined", "revoked") for x in devs)),
                                  "channel_alarms": int(edge.stats.get("channel_alarm", 0))}
    # header tampering (re-labelling a reading to another device / epoch / sequence)
    edge, devs, rng = fresh(seed=2)
    det = 0
    for j in range(2000):
        d = devs[j % len(devs)]
        now = time.time()
        m = bytearray(d.seal(B[j], int(now * 1e6)))
        fld = j % 3
        if fld == 0:
            m[1:9] = devs[(j + 1) % len(devs)].pid       # pseudonym substitution
        elif fld == 1:
            m[13:17] = struct.pack(">I", struct.unpack(">I", bytes(m[13:17]))[0] + 1000)  # sequence
        else:
            m[17:25] = struct.pack(">Q", int((now + 0.3) * 1e6))  # timestamp
        r = edge.handle_data(bytes(m), d.pid, now)[0]
        det += r != "ok"
    R["header_tampering"] = {"attempts": 2000, "detected": int(det)}

    # 3) Device impersonation / Sybil: forged admission requests without K_D, random pseudonyms
    edge, devs, rng = fresh(seed=3)
    edge.guard.pol.unauth_rate = edge.guard.pol.unauth_burst = 1e9
    edge.guard.ward = TokenBucket(1e18, 1e18, 0.0)   # every forged request must reach the HMAC check
    det = 0
    for j in range(5000):
        fake = Device(struct.pack(">Q", 10_000 + j) if j % 2 else devs[j % len(devs)].pid, C.rand(32), edge.ek)
        det += edge.handle_admission(fake.admission_request(int(time.time() * 1e6)), ("sybil", j), time.time()) is None
    R["impersonation_admission"] = {"attempts": 5000, "detected": int(det)}
    # forged DATA frames for a valid pseudonym without the session key
    det = 0
    for j in range(5000):
        d = devs[j % len(devs)]
        rogue = Device(d.pid, C.rand(32), edge.ek)
        rogue.k_e, rogue.epoch, rogue.seq = C.rand(32), d.epoch, d.seq + 1 + j
        det += edge.handle_data(rogue.seal(B[j], int(time.time() * 1e6)), d.pid, time.time())[0] != "ok"
    R["forged_data_frames"] = {"attempts": 5000, "detected": int(det)}

    # 4) Rogue edge (fog impersonation): device encapsulates to the certified key; a rogue node
    #    without dk cannot complete the key confirmation
    edge, devs, rng = fresh(seed=4)
    rogue_edge = EdgeFog(b"ROGUE001")
    det = 0
    for j in range(2000):
        d = Device(devs[0].pid, devs[0].kd, edge.ek)
        req = d.admission_request(int(time.time() * 1e6))
        rogue_edge.register(d.pid, C.rand(32))  # does not know K_D either
        ack = rogue_edge.handle_admission(req, ("x", j), time.time())
        fake_ack = ack or bytes([2]) + C.rand(48)
        det += not d.admission_finish(fake_ack)
    R["rogue_edge"] = {"attempts": 2000, "detected": int(det)}

    # 5) Insider: compromised device with valid keys
    #    (a) subtle alteration: WUSTL Data Alteration values streamed with valid tags
    edge, devs, rng = fresh(seed=5)
    d = devs[0]
    flagged = 0
    for j, v in enumerate(alt):
        r = edge.handle_data(d.seal(v, int(time.time() * 1e6)), d.pid, time.time())
        flagged += bool(edge.dev[d.pid].susp and edge.dev[d.pid].susp[-1])
    R["insider_subtle_alteration"] = {"readings": len(alt), "flagged_implausible": int(flagged),
                                      "device_suspect_at_end": bool(edge.dev[d.pid].suspect)}
    #    (b) forged alarms: abrupt injection of a deterioration (HR +60 bpm or SpO2 -15 %) for 5 s
    edge, devs, rng = fresh(seed=6)
    tot = flagged_ep = 0
    lat = []
    for ep in range(400):
        d = devs[ep % len(devs)]
        base = int(rng.integers(0, len(B) - 40))
        for k in range(20):
            edge.handle_data(d.seal(B[base + k], int(time.time() * 1e6)), d.pid, time.time())
        hit = None
        for k in range(5):
            v = dict(B[base + 20 + k])
            if ep % 2:
                v["hr"] += 60; v["pr"] += 60
            else:
                v["spo2"] = max(50.0, v["spo2"] - 15)
            edge.handle_data(d.seal(v, int(time.time() * 1e6)), d.pid, time.time())
            if hit is None and edge.dev[d.pid].susp and edge.dev[d.pid].susp[-1]:
                hit = k + 1
        for k in range(15):
            edge.handle_data(d.seal(B[base + 25 + k], int(time.time() * 1e6)), d.pid, time.time())
        tot += 1
        flagged_ep += hit is not None
        if hit:
            lat.append(hit)
    R["insider_forged_alarm"] = {"episodes": tot, "flagged": int(flagged_ep),
                                 "readings_to_flag_mean": float(np.mean(lat)) if lat else None}
    #    benign false positives of the suspicion flag over the whole benign stream (per device-hour)
    edge, devs, rng = fresh(seed=7, n_dev=1)
    d = devs[0]
    n_susp_onsets, prev = 0, False
    for j in range(len(B)):
        edge.handle_data(d.seal(B[j], int(time.time() * 1e6)), d.pid, time.time())
        s = edge.dev[d.pid].suspect
        n_susp_onsets += s and not prev
        prev = s
    R["suspicion_false_positive"] = {"benign_readings": len(B), "suspicion_onsets": int(n_susp_onsets),
                                     "per_device_hour": float(n_susp_onsets / (len(B) / 3600))}

    # 6) Key compromise: an attacker who extracts the device's current epoch key cannot decrypt
    #    readings from earlier epochs (forward-secure ratchet) - verified on real ciphertexts
    edge, devs, rng = fresh(seed=8)
    d = devs[0]
    past = []
    for e in range(5):
        d._advance_epoch(e)
        for k in range(10):
            past.append((d.epoch, d.seq + 1, d.seal(B[e * 10 + k], int(time.time() * 1e6))))
    stolen = d.k_e
    dec_ok = 0
    for ep, sq, m in past:
        try:
            C.AEAD(stolen).open(struct.pack(">IQ", ep, sq), m[HDR.size:], m[:HDR.size])
            dec_ok += 1
        except Exception:
            pass
    cur = sum(1 for ep, _, _ in past if ep == d.epoch)
    R["key_compromise"] = {"past_ciphertexts": len(past), "decryptable_with_stolen_key": int(dec_ok),
                           "of_which_current_epoch": int(cur)}

    # 7) Signed revocation: forged / replayed / valid deltas
    core = CoreFog()
    e2 = EdgeFog(b"EDGE0002")
    good = core.revocation([b"R" * 8])
    forged = bytearray(good); forged[8] ^= 1
    other = CoreFog().revocation([b"S" * 8])
    r = {"valid_applied": e2.apply_revocation(good, core.sig_pk),
         "replayed_rejected": not e2.apply_revocation(good, core.sig_pk),
         "forged_rejected": not e2.apply_revocation(bytes(forged), core.sig_pk),
         "wrong_signer_rejected": not e2.apply_revocation(other, core.sig_pk)}
    R["revocation"] = r

    # 8) Ward-level MITM (ARP spoofing): tag failures on many devices in a short window indicate a
    #    channel attack rather than device compromise
    edge, devs, rng = fresh(seed=9)
    fails = 0
    for j in range(200):
        d = devs[j % len(devs)]
        m = bytearray(d.seal(B[j], int(time.time() * 1e6)))
        m[-1] ^= 0xFF
        fails += edge.handle_data(bytes(m), d.pid, time.time())[0] == "tag"
    R["mitm_channel"] = {"modified_frames": 200, "detected": int(fails),
                         "devices_affected": len(devs), "channel_alarms": int(edge.stats.get("channel_alarm", 0)),
                         "devices_quarantined": int(sum(edge.trust.get(d.pid).state in ("quarantined", "revoked") for d in devs))}
    # authenticated misbehaviour (compromised device flooding with valid tags) -> quarantine
    edge, devs, rng = fresh(seed=10)
    edge.guard.pol.dev_rate, edge.guard.pol.dev_burst = 8.0, 16.0
    edge.guard.pol.ingress_rate, edge.guard.pol.ingress_burst = 256.0, 512.0
    edge.guard.pol.session_rate, edge.guard.pol.session_burst = 8.0, 16.0
    edge.guard.buckets.clear()
    d = devs[0]
    t0 = time.time(); k = 0; qt = None
    while k < 2000:
        t = t0 + k * 0.01   # 100 msg/s with valid keys
        r = edge.handle_data(d.seal(B[k % len(B)], int(t * 1e6)), d.pid, t)[0]
        if r == "quarantined" and qt is None:
            qt = t - t0
        k += 1
    others_ok = sum(edge.handle_data(x.seal(B[0], int(t * 1e6)), x.pid, t)[0] == "ok" for x in devs[1:])
    R["insider_valid_tag_flood"] = {"frames": 2000, "rate_per_s": 100, "quarantined_after_s": qt,
                                    "frames_dropped": int(edge.stats["rate_drop"] + edge.stats["quarantined_drop"]),
                                    "other_devices_unaffected": int(others_ok), "other_devices": len(devs) - 1}

    # 9) Dynamic key updates under attack (R2.9): while an attacker continuously replays captured
    #    frames and injects forgeries, every device rolls over 5 epochs and then re-keys with a fresh
    #    admission. Legitimate traffic must be accepted; every attack frame must be rejected, including
    #    replays of previous-epoch frames and frames under the superseded session key.
    edge, devs, rng = fresh(seed=11)
    legit_sent = legit_ok = atk_sent = atk_ok = 0
    captured, old_session = [], []
    t0 = time.time()
    for ep in range(6):
        for k in range(30):
            for d in devs:
                t = t0 + ep * 60 + k
                d._advance_epoch(ep)
                m = d.seal(B[(ep * 30 + k) % len(B)], int(t * 1e6))
                legit_sent += 1
                legit_ok += edge.handle_data(m, d.pid, t)[0] == "ok"
                captured.append(m)
                # attacker: replay a random captured frame and inject a forged frame
                rp = captured[int(rng.integers(0, len(captured)))]
                atk_sent += 1
                atk_ok += edge.handle_data(rp, ("atk", 9), t)[0] == "ok"
                fake = bytearray(m); fake[-3] ^= 0x5A
                atk_sent += 1
                atk_ok += edge.handle_data(bytes(fake), ("atk", 9), t)[0] == "ok"
    # re-key: every device re-admits (new K_0); frames under the old session key are then injected
    t_re = t0 + 6 * 60 + 1
    for d in devs:
        old_session.append(d.seal(B[0], int(t_re * 1e6)))
        req = d.admission_request(int(t_re * 1e6))
        ack = edge.handle_admission(req, ("adm", d.pid), t_re)
        assert ack and d.admission_finish(ack)
    stale_ok = sum(edge.handle_data(m, ("atk", 9), t_re + 0.5)[0] == "ok" for m in old_session)
    post_ok = sum(edge.handle_data(d.seal(B[1], int((t_re + 1) * 1e6)), d.pid, t_re + 1)[0] == "ok" for d in devs)
    R["rekey_under_attack"] = {"epochs_rolled": 5, "devices": len(devs), "legit_sent": legit_sent, "legit_accepted": legit_ok,
                               "attack_frames": atk_sent, "attack_frames_accepted": atk_ok,
                               "old_session_frames": len(old_session), "old_session_accepted": stale_ok,
                               "post_rekey_legit_accepted": post_ok, "attacker_source_blocked": ("atk", 9) in edge.guard.blocked}

    # 10) Benign false positives of guard v2 after an edge restart: the edge loses every session; each
    #     device sends frames until it learns this, then re-admits. No honest device may be blocked.
    edge, devs, rng = fresh(seed=12, n_dev=50)
    t0 = time.time()
    for d in devs:
        edge.handle_data(d.seal(B[0], int(t0 * 1e6)), d.pid, t0)
    edge.dev.clear()                                  # crash + restart: all session state lost
    blocked_honest = 0
    readm = 0
    for k in range(1, 6):                             # devices keep sending at 1 Hz; on "no_session" they re-admit
        t = t0 + k
        for d in devs:
            r = edge.handle_data(d.seal(B[k], int(t * 1e6)), d.pid, t)[0]
            if r == "no_session":
                ack = edge.handle_admission(d.admission_request(int(t * 1e6)), ("adm", d.pid), t + 0.01)
                readm += bool(ack and d.admission_finish(ack))
    t = t0 + 10
    after = sum(edge.handle_data(d.seal(B[7], int(t * 1e6)), d.pid, t)[0] == "ok" for d in devs)
    blocked_honest = sum(edge.guard.is_blocked(d.pid, t) or edge.guard.is_blocked(("adm", d.pid), t) for d in devs)
    R["edge_restart_no_false_block"] = {"devices": len(devs), "readmitted": int(readm), "accepted_after": int(after),
                                        "honest_sources_blocked": int(blocked_honest)}

    # 11) Benign-quarantine resistance (BQR), randomised adversaries: in every trial an adversary that
    #     controls any number of other sources (but not the victim's link or keys) mixes replays of the
    #     victim's captured frames, forged frames under the victim's pseudonym, bit-flipped copies,
    #     forged admissions in its name and floods, at random rates. The property: the victim's trust
    #     state never leaves probation/trusted and every one of its genuine readings is accepted.
    trials, viol, legit_sent, legit_ok, atk_frames = 200, 0, 0, 0, 0
    for tr in range(trials):
        edge, devs, rng = fresh(seed=1000 + tr, n_dev=4)
        edge.guard.pol.dev_rate, edge.guard.pol.dev_burst = 8.0, 16.0
        edge.guard.pol.ingress_rate, edge.guard.pol.ingress_burst = 256.0, 512.0
        edge.guard.pol.session_rate, edge.guard.pol.session_burst = 8.0, 16.0
        edge.guard.buckets.clear()
        vic = devs[0]
        cap = []
        t0 = time.time()
        n_src = int(rng.integers(1, 200))
        for k in range(120):                          # 30 s of the victim at 4 Hz
            t = t0 + k * 0.25
            m = vic.seal(B[(tr * 7 + k) % len(B)], int(t * 1e6))
            legit_sent += 1
            legit_ok += edge.handle_data(m, vic.pid, t)[0] == "ok"
            cap.append(m)
            for _ in range(int(rng.integers(0, 12))):
                atk_frames += 1
                src = ("adv", int(rng.integers(0, n_src)))
                a = int(rng.integers(0, 5))
                ta = t + float(rng.random()) * 0.25
                if a == 0:      # replay
                    edge.handle_data(cap[int(rng.integers(0, len(cap)))], src, ta)
                elif a == 1:    # forged frame under the victim's pseudonym
                    rogue = Device(vic.pid, C.rand(32), edge.ek)
                    rogue.k_e, rogue.epoch, rogue.seq = C.rand(32), vic.epoch, vic.seq + 1 + int(rng.integers(0, 50))
                    edge.handle_data(rogue.seal(B[k % len(B)], int(ta * 1e6)), src, ta)
                elif a == 2:    # bit-flipped copy of the newest genuine frame
                    f = bytearray(m); f[int(rng.integers(HDR.size, len(f)))] ^= 1 + int(rng.integers(0, 255))
                    edge.handle_data(bytes(f), src, ta)
                elif a == 3:    # forged admission in the victim's name
                    edge.handle_admission(Device(vic.pid, C.rand(32), edge.ek).admission_request(int(ta * 1e6)), src, ta)
                else:           # flood burst of junk frames
                    for _ in range(20):
                        edge.handle_data(cap[-1][:HDR.size] + C.rand(len(cap[-1]) - HDR.size), src, ta)
        stt = edge.trust.get(vic.pid).state
        if stt in ("quarantined", "revoked") or edge.guard.is_blocked(vic.pid, t0 + 31):
            viol += 1
    R["benign_quarantine_resistance"] = {"trials": trials, "adversarial_frames": int(atk_frames),
                                         "victim_readings": int(legit_sent), "victim_readings_accepted": int(legit_ok),
                                         "violations": int(viol)}

    # 12) Post-compromise security (self-healing epoch keys): the attacker steals the epoch key at epoch 2
    #     and records all later traffic. (a) without healing it can follow the ratchet and decrypt every later
    #     frame; (b) with one heal (fresh DHKEM(X25519) encapsulation, authenticated with K_D) it decrypts nothing
    #     after the heal; (c) an injected heal made with the stolen epoch key but without K_D is rejected.
    def run_pcs(do_heal):
        edge, devs, rng = fresh(seed=13, n_dev=1)
        d = devs[0]
        rec, stolen, heal_at = [], None, 3
        t0 = time.time()
        for e in range(6):
            t = t0 + e * 60
            if do_heal and e == heal_at:
                ack = edge.handle_heal(d.heal_request(int(t * 1e6)), d.pid, t)
                assert d.heal_finish(ack)
            else:
                d._advance_epoch(max(d.epoch, e))
            if e == 2:
                stolen = (d.epoch, d.k_e)
            for k in range(10):
                tt = t + k
                m = d.seal(B[e * 10 + k], int(tt * 1e6))
                assert edge.handle_data(m, d.pid, tt)[0] == "ok"
                rec.append((d.epoch, m))
        se, sk = stolen
        dec_after = tot_after = 0
        for ep, m in rec:
            if ep <= se:
                continue
            tot_after += 1
            k = sk
            for i in range(se + 1, ep + 1):     # attacker follows the public ratchet
                k = C.hkdf(k, b"HSFA-epoch" + struct.pack(">I", i))
            try:
                _, _, _, sq, _ = HDR.unpack_from(m)
                C.AEAD(k).open(struct.pack(">IQ", ep, sq), m[HDR.size:], m[:HDR.size]); dec_after += 1
            except Exception:
                pass
        return tot_after, dec_after
    tot0, dec0 = run_pcs(False)
    tot1, dec1 = run_pcs(True)
    edge, devs, rng = fresh(seed=14, n_dev=1)
    d = devs[0]
    t = time.time()
    att = Device(d.pid, C.rand(32), edge.ek)          # attacker: knows the epoch key, not K_D
    att.k_e, att.epoch, att.seq = d.k_e, d.epoch, d.seq
    forged_heal_ok = edge.handle_heal(att.heal_request(int(t * 1e6)), ("atk", 12), t) is not None
    still_ok = edge.handle_data(d.seal(B[0], int(t * 1e6)), d.pid, t)[0] == "ok"
    R["post_compromise_healing"] = {"frames_after_compromise": tot0, "decryptable_without_heal": dec0,
                                    "frames_after_compromise_with_heal": tot1, "decryptable_with_heal": dec1,
                                    "forged_heal_accepted": bool(forged_heal_ok), "device_unaffected": bool(still_ok)}

    # 13) Compromised edge fog (T1 insider): it holds every edge key, so it can drop, delay or fabricate
    #     escalations. Devices attest to T3 every 10 s under K_T3 (unknown to the edge); T3 audits.
    #     Strategies: honest (false-alarm check), drop all alerts, drop alerts of one patient, fabricate alerts
    #     for stable patients, go silent (drop everything incl. attestations).
    from hsfa.core import ALERT as _AL, ATT_WIN, URGENT as _U  # noqa
    from hsfa.logic import URGENT, EMERGENCY  # noqa

    def run_edge(strategy, n_dev=20, dur=300, seed=15):
        rng = np.random.default_rng(seed)
        edge = EdgeFog(b"EDGE0009")
        edge.guard.pol.dev_rate = edge.guard.pol.dev_burst = 1e9
        edge.guard.pol.ingress_rate = edge.guard.pol.ingress_burst = 1e9
        edge.guard.pol.session_rate = edge.guard.pol.session_burst = 1e9
        core = CoreFog(); core.edge_pks[edge.id] = edge.sig_pk
        devs = []
        t0 = 1_700_000_000.0
        for i in range(n_dev):
            pid, kd, kt = struct.pack(">Q", 500 + i), C.rand(32), C.rand(32)
            edge.register(pid, kd); core.register_device(pid, kt, t0)
            d = Device(pid, kd, edge.ek, kt3=kt)
            assert d.admission_finish(edge.handle_admission(d.admission_request(int(t0 * 1e6)), ("adm", pid), t0))
            devs.append(d)
        # each device: benign WUSTL stream with 0-2 injected deterioration episodes (HR +60 / SpO2 -15 for 20 s)
        episodes = {d.pid: sorted(int(x) for x in rng.integers(30, dur - 40, int(rng.integers(0, 3)))) for d in devs}
        victim = devs[0].pid
        if not episodes[victim]:
            episodes[victim] = [60]
        true_alerts, detect_t, events = 0, [], []
        agg_rej, agg_forged = [0], [0]
        hide = set()                 # (pid, window) whose attestation the compromised edge withholds
        att_dropped = [0]
        rng_l = np.random.default_rng(seed + 7)
        agg_sk = C.sig_keygen()[1]
        for k in range(dur):
            t = t0 + k
            for j, d in enumerate(devs):
                v = dict(B[(j * 977 + k) % len(B)])
                if any(e <= k < e + 20 for e in episodes[d.pid]):
                    v["hr"] += 60; v["pr"] += 60; v["spo2"] = max(70.0, v["spo2"] - 15)
                tu = int(t * 1e6)
                if d.attest_due(tu):
                    a = d.attest()
                    aw = ATT.unpack_from(a)[2]
                    lost = strategy == "honest_lossy" and rng_l.random() < 0.01      # 1% attestation loss (2x the Wi-Fi model)
                    if strategy != "silent" and (d.pid, aw) not in hide and not lost:
                        core.handle_attest(a, t)
                    else:
                        att_dropped[0] += 1
                m = d.seal(v, tu)
                if strategy.startswith("drop_readings") and d.pid == victim and any(e <= k < e + 20 for e in episodes[d.pid]):
                    if any(e == k for e in episodes[d.pid]):   # the deterioration the edge never processes
                        true_alerts += 1
                        events.append((d.pid, t))
                    continue                       # compromised edge discards the readings themselves
                verdict, vv, lvl = edge.handle_data(m, d.pid, t)
                if lvl is not None:
                    true_alerts += 1
                    events.append((d.pid, t))
                    drop = strategy in ("drop_all", "silent", "agg_drop") or (
                        strategy in ("drop_one", "drop_one_hide") and d.pid == victim)
                    if strategy == "drop_one_hide" and d.pid == victim:
                        hide.add((d.pid, int(t // ATT_WIN)))   # ... and withhold that window's attestation
                    if not drop:
                        al = edge.make_alert(d.pid, vv, lvl, tu)
                        if strategy == "agg_modify":          # compromised T2 rewrites the vitals in transit
                            al = al[:26] + struct.pack(">f", struct.unpack_from(">f", al, 26)[0] - 40.0) + al[30:]
                        ok_al = core.note_alert(al)
                        agg_rej[0] += (not ok_al)
                if strategy == "agg_forge" and k in (100, 200) and j in (5, 6):
                    # compromised T2 holds its own Ed25519 key and its hop keys, but not the edge signing key
                    fake = dict(vv); fake["hr"] = 170.0
                    body = struct.pack(">B8s8sBQ", _AL, edge.id, d.pid, EMERGENCY, tu) + READING.pack(
                        fake["hr"], fake["pr"], fake["spo2"], fake["rr"], fake["sbp"], fake["dia"], fake["temp"], 0.0)
                    agg_forged[0] += 1
                    agg_rej[0] += (not core.note_alert(body + C.sig_sign(agg_sk, body)))
                if strategy in ("fabricate", "fabricate_hide") and k in (100, 200) and j in (5, 6):
                    fake = dict(vv); fake["hr"] = 170.0
                    core.note_alert(edge.make_alert(d.pid, fake, EMERGENCY, tu))   # valid edge signature
                    if strategy == "fabricate_hide":
                        hide.add((d.pid, int(t // ATT_WIN)))
            if strategy != "silent" and k % int(ATT_WIN) == 0:      # the edge reports accepted counts
                for d in devs:
                    cnt = edge.window_counts(d.pid)
                    if strategy == "drop_readings_claim_full" and d.pid == victim:
                        cnt = {w: int(ATT_WIN) for w in range(int(t0 // ATT_WIN), int(t // ATT_WIN))}   # lies
                    core.note_edge_counts(d.pid, cnt, int(t // ATT_WIN) - 1)
            for inc in core.audit(t + 1):
                detect_t.append((inc, t + 1))
        kinds = {}
        for inc, td in detect_t:
            kinds.setdefault(inc[0], []).append(td)
        return {"true_escalations": true_alerts,
                "incidents": {k: len(v) for k, v in kinds.items()},
                "first_detection_s": (min(td for _, td in detect_t) - t0) if detect_t else None,
                "alerts_rejected_at_T3": agg_rej[0], "forged_by_T2": agg_forged[0],
                "attestations_withheld": att_dropped[0], "windows_recovered_from_history": core.att_gaps,
                "_events": events, "_det": detect_t, "_t0": t0,
                "_vic_eps": [t0 + e for e in episodes[victim] if e < dur - 2 * ATT_WIN - 3]}
    CE = {}
    for strat in ["honest", "honest_lossy", "drop_all", "drop_one", "drop_one_hide", "fabricate", "fabricate_hide",
                  "silent", "drop_readings_report_low", "drop_readings_claim_full", "agg_drop", "agg_modify", "agg_forge"]:
        r = run_edge(strat)
        lat = []
        if strat in ("drop_readings_report_low", "drop_readings_claim_full"):
            vic = struct.pack(">Q", 500)
            evs = r["_vic_eps"]
            lat = []
            for te in evs:
                ds = [td for inc, td in r["_det"] if inc[1] == vic and inc[0] in ("dropped", "suppressed") and td >= te]
                if ds:
                    lat.append(min(ds) - te)
            r["victim_episodes"] = len(evs)
            r["episodes_detected"] = len(lat)
            r["detection_latency_s_max"] = float(np.max(lat)) if lat else None
            r["incident_kind"] = sorted({inc[0] for inc, td in r["_det"] if inc[1] == vic})
        if strat in ("drop_all", "drop_one", "drop_one_hide", "agg_drop", "agg_modify"):
            elig = 0
            for pid, te in r["_events"]:
                if strat in ("drop_one", "drop_one_hide") and pid != struct.pack(">Q", 500):
                    continue
                if te > r["_t0"] + 300 - 2 * ATT_WIN - 3:    # too close to the end of the run to be audited
                    continue
                elig += 1
                ds = [td for inc, td in r["_det"] if inc[0] == "suppressed" and inc[1] == pid and td >= te]
                if ds:
                    lat.append(min(ds) - te)
            r["suppressed_escalations"] = elig
            r["suppressions_detected"] = len(lat)
            r["detection_latency_s_mean"] = float(np.mean(lat)) if lat else None
            r["detection_latency_s_max"] = float(np.max(lat)) if lat else None
        if strat in ("fabricate", "fabricate_hide"):
            r["fabrications"] = 4
            r["fabrications_detected"] = int(r["incidents"].get("fabricated", 0))
        if strat == "silent":
            r["silent_detected_after_s"] = r["first_detection_s"]
        CE[strat] = {k: v for k, v in r.items() if not k.startswith("_")}
    R["compromised_edge"] = CE


    # 14) Fog-to-fog authentication (DHKEM(X25519) ephemeral + Ed25519 certificates).
    #     Every attempt runs the real F2FInitiator / F2FResponder code.
    from hsfa.core import (FogTA, FogIdentity, F2FInitiator, F2FResponder, f2f_handshake, CERT, CERT_LEN,
                           F2F_N)
    ta = FogTA()
    now = time.time()
    t1 = FogIdentity(ta, b"EDGE0001", 1); t2 = FogIdentity(ta, b"AGG00001", 2)
    t3 = FogIdentity(ta, b"CORE0001", 3); cl = FogIdentity(ta, b"CLOUD001", 4)
    F = {}
    N_OK = 200
    ok = 0
    for i in range(N_OK):
        a, b = [(t1, t2), (t2, t3), (t3, cl), (t1, t3)][i % 4]
        r = f2f_handshake(F2FInitiator(a), F2FResponder(b))
        if r is not None and r[1].open(r[0].seal(b"ping")) == b"ping" and r[0].open(r[1].seal(b"pong")) == b"pong":
            ok += 1
    F["valid_sessions"] = {"attempts": N_OK, "established": ok}
    N = 100

    def rej(fn):
        return int(sum(fn(i) for i in range(N)))
    rogue_ta = FogTA()
    rogue = FogIdentity(rogue_ta, b"AGG00001", 2)       # right id and tier, certificate from a non-hospital TA
    F["rogue_initiator_foreign_ta"] = {"attempts": N, "rejected": rej(
        lambda i: f2f_handshake(F2FInitiator(FogIdentity(rogue_ta, b"EDGE0001", 1)), F2FResponder(t2)) is None)}
    F["rogue_responder_foreign_ta"] = {"attempts": N, "rejected": rej(
        lambda i: f2f_handshake(F2FInitiator(t1), F2FResponder(rogue)) is None)}

    def self_signed(i):                                   # attacker re-signs a real cert body with its own key
        pk, sk = C.sig_keygen()
        body = CERT.pack(b"FCRT", b"AGG00001", 2, int(now) + 86400) + pk
        x = FogIdentity(ta, b"AGG00001", 2); x.spk, x.ssk, x.cert = pk, sk, body + C.sig_sign(sk, body)
        return f2f_handshake(F2FInitiator(t1), F2FResponder(x)) is None
    F["self_signed_certificate"] = {"attempts": N, "rejected": rej(self_signed)}

    def stolen_cert(i):                                   # replays T2's genuine certificate without T2's key
        x = FogIdentity(ta, b"AGG00001", 2); x.cert = t2.cert
        return f2f_handshake(F2FInitiator(t1), F2FResponder(x)) is None
    F["stolen_certificate_no_key"] = {"attempts": N, "rejected": rej(stolen_cert)}
    old = FogIdentity(ta, b"AGG00002", 2, expiry=int(now) - 60)
    F["expired_certificate"] = {"attempts": N, "rejected": rej(
        lambda i: f2f_handshake(F2FInitiator(t1), F2FResponder(old)) is None)}
    F["revoked_fog_node"] = {"attempts": N, "rejected": rej(
        lambda i: f2f_handshake(F2FInitiator(t1, revoked={b"AGG00001"}), F2FResponder(t2)) is None
        and f2f_handshake(F2FInitiator(t2), F2FResponder(t3, revoked={b"AGG00001"})) is None)}
    t1b = FogIdentity(ta, b"EDGE0002", 1)
    F["tier_violation"] = {"attempts": N, "rejected": rej(           # edge -> cloud, edge -> edge
        lambda i: f2f_handshake(F2FInitiator(t1), F2FResponder(cl)) is None
        and f2f_handshake(F2FInitiator(t1), F2FResponder(t1b)) is None)}

    def m1_replay(i):
        rsp = F2FResponder(t2); ini = F2FInitiator(t1)
        m1 = ini.start(); h, m2 = rsp.respond(m1)
        m3, _ = ini.finish(m2); rsp.finish(h, m3)
        return rsp.respond(m1) is None                    # same responder: nonce cache
    F["m1_replay_same_responder"] = {"attempts": N, "rejected": rej(m1_replay)}

    def m1_replay_restart(i):                             # responder restarted (cache lost): no session completes
        ini = F2FInitiator(t1); m1 = ini.start()
        rsp = F2FResponder(t2); h, m2 = rsp.respond(m1); m3, _ = ini.finish(m2); rsp.finish(h, m3)
        rsp2 = F2FResponder(t2); r = rsp2.respond(m1)
        if r is None:
            return True
        h2, _m2 = r
        return rsp2.finish(h2, m3) is None and rsp2.finish(h2, C.rand(len(m3))) is None
    F["m1_replay_after_restart"] = {"attempts": N, "rejected": rej(m1_replay_restart)}

    def m2_replay(i):                                     # old M2 shown to a new initiator
        ini = F2FInitiator(t1); rsp = F2FResponder(t2); h, m2 = rsp.respond(ini.start())
        ini2 = F2FInitiator(t1); ini2.start()
        return ini2.finish(m2) is None
    F["m2_replay_new_initiator"] = {"attempts": N, "rejected": rej(m2_replay)}

    def mitm_ek(i):                                       # attacker swaps the ephemeral key in M1 for its own
        ini = F2FInitiator(t1); rsp = F2FResponder(t2)
        m1 = ini.start(); ek_a, dk_a = C.kem_keygen()
        o = 4 + CERT_LEN
        r = rsp.respond(m1[:o] + ek_a + m1[o + C.KEM_PK:])
        return r is None or ini.finish(r[1]) is None
    F["mitm_replace_ek_in_M1"] = {"attempts": N, "rejected": rej(mitm_ek)}

    def mitm_ct(i):                                       # attacker re-encapsulates to the initiator's key
        ini = F2FInitiator(t1); rsp = F2FResponder(t2)
        m1 = ini.start(); h, m2 = rsp.respond(m1)
        ct_a, _ = C.kem_encaps(ini.ek)
        o = 4 + CERT_LEN
        return ini.finish(m2[:o] + ct_a + m2[o + C.KEM_CT:]) is None
    F["mitm_replace_ct_in_M2"] = {"attempts": N, "rejected": rej(mitm_ct)}

    def bitflip(i):                                       # random single-bit flip anywhere in M1 / M2 / M3
        rng_b = np.random.default_rng(1000 + i)
        ini = F2FInitiator(t1); rsp = F2FResponder(t2)
        m1 = bytearray(ini.start()); which = i % 3
        if which == 0:
            p = int(rng_b.integers(0, len(m1))); m1[p] ^= 1 << int(rng_b.integers(0, 8))
            r = rsp.respond(bytes(m1))
            if r is None:
                return True
            f = ini.finish(r[1])
            return f is None or rsp.finish(r[0], f[0]) is None
        h, m2 = rsp.respond(bytes(m1)); m2 = bytearray(m2)
        if which == 1:
            p = int(rng_b.integers(0, len(m2))); m2[p] ^= 1 << int(rng_b.integers(0, 8))
            return ini.finish(bytes(m2)) is None
        m3, _ = ini.finish(bytes(m2)); m3 = bytearray(m3)
        p = int(rng_b.integers(0, len(m3))); m3[p] ^= 1 << int(rng_b.integers(0, 8))
        return rsp.finish(h, bytes(m3)) is None
    F["bit_flip_any_message"] = {"attempts": 300, "rejected": int(sum(bitflip(i) for i in range(300)))}

    def m3_forgery(i):                                    # attacker finishes for a real M1 it relayed
        ini = F2FInitiator(t1); rsp = F2FResponder(t2); h, m2 = rsp.respond(ini.start())
        return rsp.finish(h, C.rand(C.SIG_LEN + 32)) is None
    F["m3_forgery"] = {"attempts": N, "rejected": rej(m3_forgery)}

    def hop_replay(i):
        hi, hr = f2f_handshake(F2FInitiator(t1), F2FResponder(t2))
        m = hi.seal(b"alert"); hr.open(m)
        try:
            hr.open(m); return False
        except Exception:
            return True
    F["hop_record_replay"] = {"attempts": N, "rejected": rej(hop_replay)}

    def fwd_secrecy(i):
        # an eavesdropper records M1..M3 and a hop record, then steals both long-term Ed25519 keys and the TA key.
        # The session key depends only on the erased ephemeral dk: we check the initiator kept no key material
        # and that a fresh decapsulation with any other key does not reproduce ks.
        ini = F2FInitiator(t1); rsp = F2FResponder(t2)
        m1 = ini.start(); h, m2 = rsp.respond(m1); m3, hop = ini.finish(m2)
        o = 4 + CERT_LEN; ct = m2[o:o + C.KEM_CT]
        _, dk_guess = C.kem_keygen()
        th = C.sha256(m1 + m2[:o + C.KEM_CT + F2F_N])
        k = C.hkdf(C.kem_decaps(dk_guess, ct), b"HSFA-F2F" + th, 64)
        return ini.dk is None and k[32:] != hop.key
    F["forward_secrecy_after_key_leak"] = {"attempts": N, "session_keys_recovered": N - rej(fwd_secrecy)}
    m1 = F2FInitiator(t1).start()
    _h, m2 = F2FResponder(t2).respond(m1)
    F["message_sizes_B"] = {"M1": len(m1), "M2": len(m2), "M3": C.SIG_LEN + 32, "certificate": CERT_LEN,
                            "total": len(m1) + len(m2) + C.SIG_LEN + 32}
    R["f2f_authentication"] = F

    # 15) Clock skew between a device and the edge versus the freshness window Delta_T = 2 s.
    from hsfa.core import DELTA_T
    CS = {}
    for off in [0.0, 0.5, 1.0, 1.5, 1.9, 2.1, 2.5, 5.0]:
        edge, devs, _ = fresh(10, seed=40)
        acc = tot = 0
        for k in range(60):
            t = time.time()
            for j, d in enumerate(devs):
                v = dict(B[(j * 31 + k) % len(B)])
                verdict, _, _ = edge.handle_data(d.seal(v, int((t + off) * 1e6)), d.pid, t)
                tot += 1; acc += (verdict == "ok")
        CS[str(off)] = {"frames": tot, "accepted": acc, "fraction": acc / tot}
    R["clock_skew"] = {"delta_t_s": DELTA_T, "by_offset_s": CS}


    # 16) Identity layers and source binding (device identity / authenticated session / network ingress).
    #     The ingress label is what the access network attaches to a frame (AP | association or port | MAC).
    #     Attacks that forge or take over that label: MAC cloning, IP spoofing, ARP manipulation, a compromised
    #     access point, roaming between access points and a front-run admission. Production rate limits.
    ID = {}

    def prod_edge(n_dev=4, seed=0, kt3=False):
        edge = EdgeFog(b"EDGE0016")
        core = CoreFog(); core.edge_pks[edge.id] = edge.sig_pk
        t0 = 1_700_100_000.0
        devs = []
        for i in range(n_dev):
            pid, kd = struct.pack(">Q", 7000 + seed * 10 + i), C.rand(32)
            kt = C.rand(32)
            edge.register(pid, kd); core.register_device(pid, kt, t0, kd=kd)
            d = Device(pid, kd, edge.ek, kt3=kt if kt3 else None)
            d.ingress = ("AP1", "mac-%d" % i)
            assert d.admission_finish(edge.handle_admission(d.admission_request(int(t0 * 1e6)), d.ingress, t0))
            devs.append(d)
        return edge, core, devs, t0

    def junk_for(d, t, seq):
        hdr = HDR.pack(0x10, d.pid, d.epoch, seq, int(t * 1e6))
        return hdr + C.rand(READING.size + 16)

    def state(edge, d):
        return edge.trust.get(d.pid).state

    def deliver(edge, core, m, src, t):
        """Edge processing of one frame; an escalation is signed and sent to T3 as in the real system."""
        verdict, vv, lvl = edge.handle_data(m, src, t)
        if lvl is not None:
            core.note_alert(edge.make_alert(m[1:9], vv, lvl, HDR.unpack_from(m)[4]))
        return verdict

    # (a) MAC clone: the attacker transmits with the device's own ingress label (junk tags or replays).
    clone = {}
    for rate in (10, 50, 200, 1000):
        for mode in ("junk", "replay"):
            edge, core, devs, t0 = prod_edge(seed=1)
            d = devs[0]
            ok = sent = 0; last = None; seq_j = 10 ** 6; t_first = None
            for k in range(120):
                t = t0 + 1 + k
                m = d.seal(B[k % len(B)], int(t * 1e6))
                for a in range(rate):                     # attacker frames interleaved within the second
                    ta = t + (a + 0.5) / rate - 0.5
                    if mode == "junk" or last is not None:
                        t_first = ta if t_first is None else t_first
                    if mode == "junk":
                        seq_j += 1
                        edge.handle_data(junk_for(d, ta, seq_j), d.ingress, ta)
                    elif last is not None:
                        edge.handle_data(last, d.ingress, ta)
                sent += 1
                ok += edge.handle_data(m, d.ingress, t)[0] == "ok"
                last = m
            st = edge.dev[d.pid]
            clone[f"{mode}_{rate}_per_s"] = {
                "device_state": state(edge, d), "quarantined_or_revoked": state(edge, d) in ("quarantined", "revoked"),
                "genuine_accepted": ok, "genuine_sent": sent,
                "channel_alarm_after_s": None if st.chan_alarm_t is None else round(st.chan_alarm_t - t_first, 3),
                "ingress_blocked": bool(edge.guard.is_blocked(d.ingress, t0 + 121))}
    ID["mac_clone"] = clone

    # (b) IP spoofing: same IP as the device but another MAC/AP; the ingress label is not taken from the IP
    #     header, so the attacker is a different ingress and is charged and blocked.
    edge, core, devs, t0 = prod_edge(seed=2)
    d = devs[0]; atk = ("AP1", "mac-attacker", "ip-of-" + d.pid.hex())
    ok = 0; caps = []
    for k in range(60):
        t = t0 + 1 + k
        m = d.seal(B[k % len(B)], int(t * 1e6))
        edge.handle_data(m, atk, t - 0.001)                 # copy delivered first from the spoofed ingress
        ok += edge.handle_data(m, d.ingress, t)[0] == "ok"
        edge.handle_data(junk_for(d, t, 10 ** 6 + k), atk, t + 0.2)
        caps.append(m)
    ID["ip_spoof"] = {"genuine_accepted": ok, "genuine_sent": 60, "device_state": state(edge, d),
                      "attacker_blocked": bool(edge.guard.is_blocked(atk, t0 + 61)),
                      "copies_accepted": int(edge.stats.get("accepted", 0) - ok)}

    # (c) ARP manipulation (on-path): the attacker relays the device's frames. Variant 1 relays under its own
    #     MAC (frames arrive on another ingress); variant 2 keeps the device's MAC and drops 30% and alters 10%.
    #     T3's delivery audit compares attested counts with the counts the honest edge reports.
    arp = {}
    for variant in ("relay_own_mac", "relay_cloned_mac"):
        edge, core, devs, t0 = prod_edge(seed=3, kt3=True)
        d = devs[0]; mitm = ("AP1", "mac-mitm")
        rng_a = np.random.default_rng(31)
        ok = 0; det_t = None; kinds = set()
        for k in range(120):
            t = t0 + 1 + k
            tu = int(t * 1e6)
            if d.attest_due(tu):
                core.handle_attest(d.attest(), t)
            m = d.seal(B[k % len(B)], tu)
            if variant == "relay_own_mac":
                r = deliver(edge, core, m, mitm, t)
            else:
                x = rng_a.random()
                if x < 0.3:
                    r = "dropped"
                elif x < 0.4:
                    mm = bytearray(m); mm[-1] ^= 1; r = deliver(edge, core, bytes(mm), d.ingress, t)
                else:
                    r = deliver(edge, core, m, d.ingress, t)
            ok += r == "ok"
            if k % 10 == 0:
                core.note_edge_counts(d.pid, edge.window_counts(d.pid), int(t // ATT_WIN) - 1)
            for inc in core.audit(t + 1):
                if inc[1] == d.pid:
                    kinds.add(inc[0])
                    det_t = det_t or (t + 1 - t0 - 1)
        st = edge.dev[d.pid]
        arp[variant] = {"genuine_accepted": ok, "genuine_sent": 120, "device_state": state(edge, d),
                        "mitm_blocked": bool(edge.guard.is_blocked(mitm, t0 + 121)),
                        "channel_alarm": st.chan_alarm_t is not None, "t3_incidents": sorted(kinds),
                        "t3_detection_s": det_t}
    ID["arp_mitm"] = arp

    # (d) Compromised access point: it controls every label. (i) stamps attacker junk with the device's label
    #     (as a MAC clone); (ii) re-labels the device's genuine frames at random; (iii) also drops attestations.
    apc = {}
    for variant in ("label_junk_as_device", "relabel_genuine", "relabel_and_drop_attest"):
        edge, core, devs, t0 = prod_edge(seed=4, kt3=True)
        d = devs[0]
        ok = 0; kinds = set(); det_t = None; seq_j = 10 ** 6
        for k in range(120):
            t = t0 + 1 + k
            tu = int(t * 1e6)
            if d.attest_due(tu):
                a = d.attest()
                if variant != "relabel_and_drop_attest":
                    core.handle_attest(a, t)
            m = d.seal(B[k % len(B)], tu)
            if variant == "label_junk_as_device":
                for a_ in range(40):
                    seq_j += 1
                    edge.handle_data(junk_for(d, t - 0.5 + a_ / 40, seq_j), d.ingress, t - 0.5 + a_ / 40)
                r = deliver(edge, core, m, d.ingress, t)
            else:
                r = deliver(edge, core, m, ("AP1", "random-%d" % k), t)
            ok += r == "ok"
            if k % 10 == 0:
                core.note_edge_counts(d.pid, edge.window_counts(d.pid), int(t // ATT_WIN) - 1)
            for inc in core.audit(t + 1):
                if inc[1] == d.pid:
                    kinds.add(inc[0]); det_t = det_t or (t + 1 - t0 - 1)
        apc[variant] = {"genuine_accepted": ok, "genuine_sent": 120, "device_state": state(edge, d),
                        "quarantined_or_revoked": state(edge, d) in ("quarantined", "revoked"),
                        "t3_incidents": sorted(kinds), "t3_detection_s": det_t}
    ID["ap_compromise"] = apc

    # (e) Source migration (roaming AP1 -> AP2): with an authenticated REBIND no reading is lost; a copied
    #     REBIND front-run from another ingress, a replayed REBIND and a REBIND without the key are rejected.
    edge, core, devs, t0 = prod_edge(seed=5)
    d = devs[0]; ok = 0; atk = ("AP2", "mac-attacker")
    rej = {"front_run_copy": 0, "replayed": 0, "no_key": 0}
    old_rb = None
    for k in range(120):
        t = t0 + 1 + k
        if k == 60:
            rb = d.rebind_request(("AP2", "mac-0"), int((t - 0.5) * 1e6))
            rej["front_run_copy"] += not edge.handle_rebind(rb, atk, t - 0.5)      # attacker copy arrives first
            assert edge.handle_rebind(rb, d.ingress, t - 0.49)
            old_rb = rb
        if k == 90:
            rej["replayed"] += not edge.handle_rebind(old_rb, atk, t - 0.3)
            fake = HDR.pack(0x14, d.pid, d.epoch, d.seq + 5, int((t - 0.2) * 1e6)) + ingress_id(atk) + C.rand(32)
            rej["no_key"] += not edge.handle_rebind(fake, atk, t - 0.2)
        ok += edge.handle_data(d.seal(B[k % len(B)], int(t * 1e6)), d.ingress, t)[0] == "ok"
    # roaming without REBIND: frames from the new ingress are not accepted (the binding never moves silently)
    edge2, core2, devs2, t02 = prod_edge(seed=6)
    d2 = devs2[0]; d2.ingress = ("AP2", "mac-0")
    nb = sum(edge2.handle_data(d2.seal(B[k], int((t02 + 1 + k) * 1e6)), d2.ingress, t02 + 1 + k)[0] == "ok" for k in range(10))
    ID["migration"] = {"genuine_accepted": ok, "genuine_sent": 120, "device_state": state(edge, d),
                       "attacks_rejected": rej, "attempts_each": 1,
                       "accepted_without_rebind": int(nb), "sent_without_rebind": 10}

    # (f) Admission front-running: a copy of the device's ADM delivered first from another ingress binds
    #     nothing and does not consume the nonce; a duplicate from the device's own ingress gets the same ACK;
    #     a later replay cannot replace the active session.
    fr = {"trials": 200, "copy_rejected": 0, "genuine_accepted": 0, "session_bound_to_device": 0,
          "duplicate_answered": 0, "old_session_kept_after_replay": 0}
    for j in range(200):
        edge, core, devs, t0 = prod_edge(n_dev=1, seed=100 + j)
        d = devs[0]
        t = t0 + 5
        req = d.admission_request(int(t * 1e6))
        fr["copy_rejected"] += edge.handle_admission(req, ("AP1", "mac-attacker-%d" % j), t) is None
        ack = edge.handle_admission(req, d.ingress, t + 0.01)
        fr["genuine_accepted"] += ack is not None and d.admission_finish(ack)
        fr["session_bound_to_device"] += edge.dev[d.pid].src == d.ingress
        fr["duplicate_answered"] += edge.handle_admission(req, d.ingress, t + 0.02) == ack
        edge.handle_admission(req, ("AP1", "mac-attacker-%d" % j), t + 0.5)          # replay later
        fr["old_session_kept_after_replay"] += edge.handle_data(d.seal(B[0], int((t + 1) * 1e6)), d.ingress, t + 1)[0] == "ok"
    ID["admission_front_run"] = fr

    # (g) Fail-over after a compromised edge is revoked: T3 issues a fresh K_D (to the sibling over the fog-to-fog
    #     session, to the device under K_T3), so the revoked edge's copy of the old K_D is useless.
    fo = {"devices": 20, "forged_admissions_by_revoked_edge": 0, "forged_accepted": 0, "readmitted": 0}
    edge, core, devs, t0 = prod_edge(n_dev=20, seed=7, kt3=True)
    sib = EdgeFog(b"EDGE0017")
    t = t0 + 30
    for d in devs:
        old_kd = d.kd
        kd_new, wrap = core.rekey_device(d.pid)
        sib.register(d.pid, kd_new)
        assert d.install_kd(wrap)
        # the revoked edge still knows old_kd and forges an admission in the device's name at the sibling
        fake = Device(d.pid, old_kd, sib.ek); fake.ingress = ("AP3", "mac-revoked-edge")
        fo["forged_admissions_by_revoked_edge"] += 1
        fo["forged_accepted"] += sib.handle_admission(fake.admission_request(int(t * 1e6)), fake.ingress, t) is not None
        d.edge_ek = sib.ek; d.ingress = ("AP3", d.ingress[1])
        ack = sib.handle_admission(d.admission_request(int(t * 1e6)), d.ingress, t + 0.01)
        fo["readmitted"] += ack is not None and d.admission_finish(ack)
    ID["failover_rekey"] = fo

    # (h) Strong BQR: randomised adversaries that may ALSO transmit from the victim's ingress (clone / AP
    #     compromise) with junk, replays, forged admissions and rebinds. Property checked: the victim is
    #     never quarantined or revoked (no assumption on the access network). Availability is reported.
    trials, viol, g_sent, g_ok, af = 200, 0, 0, 0, 0
    for tr in range(trials):
        edge, core, devs, t0 = prod_edge(n_dev=3, seed=200 + tr)
        rng_b = np.random.default_rng(5000 + tr)
        vic = devs[0]; cap = []; seq_j = 10 ** 6
        n_src = int(rng_b.integers(1, 50)); rate = float(rng_b.uniform(1, 100)); p_clone = float(rng_b.uniform(0, 1))
        for k in range(60):
            t = t0 + 1 + k
            m = vic.seal(B[k % len(B)], int(t * 1e6))
            g_sent += 1
            n_a = int(rng_b.poisson(rate))
            for a in range(n_a):
                ta = t - 0.5 + (a + 1) / (n_a + 1)
                src = vic.ingress if rng_b.random() < p_clone else ("ATK", int(rng_b.integers(0, n_src)))
                kind = rng_b.integers(0, 5)
                af += 1
                if kind == 0 and cap:
                    edge.handle_data(cap[int(rng_b.integers(0, len(cap)))], src, ta)
                elif kind == 1:
                    seq_j += 1; edge.handle_data(junk_for(vic, ta, seq_j), src, ta)
                elif kind == 2:
                    fake = Device(vic.pid, C.rand(32), edge.ek); fake.ingress = src
                    edge.handle_admission(fake.admission_request(int(ta * 1e6)), src, ta)
                elif kind == 3:
                    fk = HDR.pack(0x14, vic.pid, vic.epoch, seq_j, int(ta * 1e6)) + ingress_id(src) + C.rand(32)
                    seq_j += 1; edge.handle_rebind(fk, src, ta)
                else:
                    rogue = Device(vic.pid, C.rand(32), edge.ek); rogue.k_e = C.rand(32); rogue.seq = seq_j; seq_j += 1
                    edge.handle_data(rogue.seal(B[0], int(ta * 1e6)), src, ta)
            g_ok += edge.handle_data(m, vic.ingress, t)[0] == "ok"
            cap.append(m)
        viol += state(edge, vic) in ("quarantined", "revoked")
    ID["bqr_strong"] = {"trials": trials, "adversarial_frames": af, "violations_quarantine_or_revoke": viol,
                        "victim_readings": g_sent, "victim_readings_accepted": g_ok}

    # (i) Replays across an epoch roll-over: a MAC clone replays the device's genuine frames of the previous
    #     epoch in the seconds after each roll-over (the edge still holds that epoch's key for late frames).
    #     Each such frame must be accepted at most once, so the session bucket never overflows.
    ro = {}
    for rate in (10, 50, 200):
        edge, core, devs, t0 = prod_edge(seed=3)
        d = devs[0]; ok = sent = 0; prev_ep = []; acc_replay = 0; dur = 300
        for k in range(dur):
            t = t0 + 1 + k
            ep_before = d.epoch
            m = d.seal(B[k % len(B)], int(t * 1e6), sim_t=1 + k)
            if d.epoch != ep_before:
                prev_ep = cap_ep[-3:]
            cap_ep = (cap_ep if d.epoch == ep_before and k else []) + [m]
            sent += 1
            ok += edge.handle_data(m, d.ingress, t)[0] == "ok"
            if prev_ep:                                   # within 2 s after the roll-over
                for a in range(rate):
                    ta = t + (a + 0.5) / rate - 0.5
                    acc_replay += edge.handle_data(prev_ep[a % len(prev_ep)], d.ingress, ta)[0] == "ok"
                if d.seq >= 2:
                    prev_ep = []
        ro[f"clone_{rate}_per_s"] = {"rollovers": int(d.epoch), "genuine_sent": sent, "genuine_accepted": ok,
                                     "replays_accepted": acc_replay, "device_state": state(edge, d),
                                     "quarantined_or_revoked": state(edge, d) in ("quarantined", "revoked")}
    ID["epoch_rollover_replay"] = ro

    # (j) Strong BQR across epoch roll-overs: as (h), but each trial lasts 150 s (two roll-overs), and the
    #     replays also target the previous epoch's frames right after each roll-over.
    trials, viol, g_sent, g_ok, af = 200, 0, 0, 0, 0
    for tr in range(trials):
        edge, core, devs, t0 = prod_edge(n_dev=3, seed=400 + tr)
        rng_b = np.random.default_rng(7000 + tr)
        vic = devs[0]; cap = []; seq_j = 10 ** 6
        n_src = int(rng_b.integers(1, 50)); rate = float(rng_b.uniform(1, 100)); p_clone = float(rng_b.uniform(0, 1))
        for k in range(150):
            t = t0 + 1 + k
            m = vic.seal(B[k % len(B)], int(t * 1e6), sim_t=1 + k)
            g_sent += 1
            n_a = int(rng_b.poisson(rate))
            for a in range(n_a):
                ta = t - 0.5 + (a + 1) / (n_a + 1)
                src = vic.ingress if rng_b.random() < p_clone else ("ATK", int(rng_b.integers(0, n_src)))
                kind = rng_b.integers(0, 5)
                af += 1
                if kind == 0 and cap:
                    pick = cap[-1 - int(rng_b.integers(0, min(3, len(cap))))] if rng_b.random() < 0.5 else cap[int(rng_b.integers(0, len(cap)))]
                    edge.handle_data(pick, src, ta)
                elif kind == 1:
                    seq_j += 1; edge.handle_data(junk_for(vic, ta, seq_j), src, ta)
                elif kind == 2:
                    fake = Device(vic.pid, C.rand(32), edge.ek); fake.ingress = src
                    edge.handle_admission(fake.admission_request(int(ta * 1e6)), src, ta)
                elif kind == 3:
                    fk = HDR.pack(0x14, vic.pid, vic.epoch, seq_j, int(ta * 1e6)) + ingress_id(src) + C.rand(32)
                    seq_j += 1; edge.handle_rebind(fk, src, ta)
                else:
                    rogue = Device(vic.pid, C.rand(32), edge.ek); rogue.k_e = C.rand(32); rogue.epoch = vic.epoch; rogue.seq = seq_j; seq_j += 1
                    edge.handle_data(rogue.seal(B[0], int(ta * 1e6)), src, ta)
            g_ok += edge.handle_data(m, vic.ingress, t)[0] == "ok"
            cap.append(m)
        viol += state(edge, vic) in ("quarantined", "revoked")
    ID["bqr_strong_epochs"] = {"trials": trials, "seconds_per_trial": 150, "adversarial_frames": af,
                               "violations_quarantine_or_revoke": viol,
                               "victim_readings": g_sent, "victim_readings_accepted": g_ok}
    R["identity_binding"] = ID

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(R, open(OUT, "w"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()