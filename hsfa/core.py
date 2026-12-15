"""HSFA-ES protocol entities: device, edge fog (T1), aggregation fog (T2), core fog (T3).

This is the actual implementation used by the networked prototype (prototype.py) and
for calibrating the simulator (calibrate.py). Every security operation is real.

Message types (1 byte):
  0x01 ADM_REQ   device -> edge   PID|Nd|T|I|ct|mu          (DHKEM(X25519) encapsulation + HMAC; I = ingress claim)
  0x02 ADM_ACK   edge -> device   Nf|tau
  0x10 DATA      device -> edge   PID|epoch|seq|T|AEAD(K_e, reading, AD=hdr)
  0x20 SUMMARY   edge -> T2       AEAD over the F2F session (per-ward batch)
  0x21 ALERT     edge -> T2 -> T3 alert body + Ed25519 signature of the issuing edge
  0x30 REVOKE    T3 -> T2 -> T1   signed revocation delta (Ed25519)
  0x11 HEAL      device -> edge   hdr|ct|HMAC(K_D)  fresh DHKEM(X25519) encapsulation mixed into the epoch key
  0x12 HEAL_ACK  edge -> device   HMAC(K_{e+1}, "heal-ack")
  0x13 ATTEST    device -> (edge) -> T3   PID|window|count|max level|digest|level history|HMAC(K_T3)
  0x14 REBIND    device -> edge   hdr|I'|HMAC(K_e)  authenticated move of the session to a new ingress (roaming)
  0x15 KD_WRAP   T3 -> (edge) -> device  AEAD(K_T3, K_D')  fresh registration key after an edge is revoked

Three identities are kept apart (Section IV-E of the paper):
  device identity   PID_i with K_D,i (long-term, registered by the TA)
  session identity  the admitted session of PID_i: K_0 -> K_e, epoch, sequence window
  ingress identity  the link label the access network attaches to a frame (AP, port/association, MAC);
                    observed, never trusted on its own.
Trust and quarantine belong to the device identity and change only on evidence authenticated under the
session; failures are charged to the ingress identity; the binding session -> ingress is created only by an
authenticated message that names the observed ingress (ADM, REBIND).
"""
from __future__ import annotations

import struct
import time
from dataclasses import dataclass, field

from cryptography.exceptions import InvalidTag

from . import crypto as C
from .logic import (EMERGENCY, URGENT, AdmissionPolicy, Escalator, ForwardingPolicy, PlausibilityChecker,
                    SourceGuard, TokenBucket, TrustManager, TrustPolicy, TRUST_QUARANTINED, TRUST_REVOKED)

ADM_REQ, ADM_ACK, DATA, SUMMARY, ALERT, REVOKE = 0x01, 0x02, 0x10, 0x20, 0x21, 0x30
HEAL, HEAL_ACK, ATTEST, REBIND, KD_WRAP = 0x11, 0x12, 0x13, 0x14, 0x15
ATT = struct.Struct(">B8sIHB32s8s")       # type, PID, window, count, max level, digest, levels of the 8 previous
                                          # windows (56 bytes) + 32-byte HMAC
ATT_HIST = 8
ING_LEN = 16                              # ingress claim carried in ADM / REBIND
ATT_WIN = 10.0                            # s, attestation window
HEAL_EVERY = 10                           # epochs between self-healing re-keys (10 min with 60-s epochs)
HDR = struct.Struct(">B8sIIQ")          # type, PID, epoch, seq, timestamp_us  (25 bytes)
READING = struct.Struct(">8f")           # hr, pr, spo2, rr, sbp, dia, temp, st (32 bytes)
DELTA_T = 2.0                            # s, freshness window
SUSP_WIN, SUSP_K = 30, 3                 # integrity suspicion: >=3 implausible readings in the last 30
REPLAY_WIN = 64


def now_us() -> int:
    return int(time.time() * 1e6)


def epoch_key_chain(k0: bytes, e: int) -> bytes:
    k = k0
    for i in range(1, e + 1):
        k = C.hkdf(k, b"HSFA-epoch" + struct.pack(">I", i))
    return k


def nonce_of(epoch: int, seq: int) -> bytes:
    return struct.pack(">IQ", epoch, seq)


_AEAD_CACHE: dict = {}


def aead_for(key: bytes) -> "C.AEAD":
    """AES-GCM context cache: the key schedule is computed once per epoch key, not once per reading."""
    a = _AEAD_CACHE.get(key)
    if a is None:
        if len(_AEAD_CACHE) > 20000:
            _AEAD_CACHE.clear()
        a = _AEAD_CACHE[key] = C.AEAD(key)
    return a


def ingress_id(label) -> bytes:
    """Fixed-length identifier of an ingress label (in a deployment: AP id | port or association | MAC)."""
    if isinstance(label, tuple) and len(label) == 2 and label[0] == "adm":
        label = label[1]
    raw = label if isinstance(label, (bytes, bytearray)) else repr(label).encode()
    return C.sha256(b"HSFA-ingress" + bytes(raw))[:ING_LEN]


def ingress_of(src):
    """Ingress label of a received frame (the prototype tags admission sockets as ("adm", pid))."""
    return src[1] if isinstance(src, tuple) and len(src) == 2 and src[0] == "adm" else src


def heal_key(k_e: bytes, ss: bytes, new_epoch: int) -> bytes:
    return C.hkdf(k_e + ss, b"HSFA-heal" + struct.pack(">I", new_epoch))


# ============================================================================= device
class Device:
    """Medical device / sensor hub. Holds K_D (registration key shared with its home edge
    via the trusted registration authority), its pseudonym and the certified DHKEM(X25519) key
    of the edge fog it is attached to."""

    def __init__(self, pid: bytes, kd: bytes, edge_ek: bytes, epoch_len: float = 60.0, kt3: bytes | None = None,
                 policy: ForwardingPolicy | None = None):
        self.pid, self.kd, self.edge_ek, self.epoch_len = pid, kd, edge_ek, epoch_len
        # K_T3: second registration key shared only with the hospital core (T3), never with the edge
        self.kt3 = kt3
        self.esc = Escalator(policy or ForwardingPolicy())
        self.att_w, self.att_n, self.att_lvl, self.att_dg = None, 0, 0, b"\x00" * 32
        self.att_hist = [0xFF] * ATT_HIST         # levels of the previous windows (0xFF: unknown)
        self.ingress = None                       # own ingress label (AP | association | MAC); None -> PID
        self._heal_ss = None
        self.k0 = None
        self.k_e = None
        self.epoch = 0
        self.seq = 0
        self.t0 = None
        self._nd = None
        self._ss = None

    # -- admission (one DHKEM(X25519) encapsulation + one HMAC; no signature on the device)
    def admission_request(self, t_us: int | None = None) -> bytes:
        t_us = t_us or now_us()
        self._nd = C.rand(16)
        ct, ss = C.kem_encaps(self.edge_ek)
        self._ss = ss
        body = self.pid + self._nd + struct.pack(">Q", t_us) + self.ingress_claim() + ct
        mu = C.hmac256(self.kd, body)
        return bytes([ADM_REQ]) + body + mu

    def ingress_claim(self) -> bytes:
        return ingress_id(self.pid if self.ingress is None else self.ingress)

    # -- roaming: move the session to a new ingress with a message authenticated under the current epoch key
    def rebind_request(self, new_label, t_us: int | None = None) -> bytes:
        t_us = t_us or now_us()
        self.ingress = new_label
        self.seq += 1
        hdr = HDR.pack(REBIND, self.pid, self.epoch, self.seq, t_us)
        claim = self.ingress_claim()
        return hdr + claim + C.hmac256(self.k_e, hdr + claim)

    # -- fresh registration key delivered by T3 after the home edge is revoked
    def install_kd(self, wrapped: bytes) -> bool:
        try:
            self.kd = C.AEAD(self.kt3).open(wrapped[:12], wrapped[12:], b"HSFA-KD" + self.pid)
            return True
        except Exception:
            return False

    def admission_finish(self, ack: bytes) -> bool:
        nf, tau = ack[1:17], ack[17:49]
        k0 = C.hkdf(self._ss + self.kd, b"HSFA-session" + self._nd + nf)
        if not C.ct_eq(tau, C.hmac256(k0, b"ack" + self._nd + nf)):
            return False
        self.k0 = self.k_e = k0
        self.epoch, self.seq, self.t0 = 0, 0, time.time()
        self._ss = None  # erase
        return True

    def _advance_epoch(self, e: int):
        while self.epoch < e:
            self.epoch += 1
            self.k_e = C.hkdf(self.k_e, b"HSFA-epoch" + struct.pack(">I", self.epoch))  # previous key erased
            self.seq = 0

    # -- per-reading dynamic tag (AEAD under the current epoch key, bound to context)
    def seal(self, v: dict, t_us: int | None = None, pad_to: int = 0, sim_t: float | None = None,
             extra: bytes = b"") -> bytes:
        t_us = t_us or now_us()
        if sim_t is not None:
            self._advance_epoch(int(sim_t // self.epoch_len))
        self.seq += 1
        hdr = HDR.pack(DATA, self.pid, self.epoch, self.seq, t_us)
        pt = READING.pack(v["hr"], v["pr"], v["spo2"], v["rr"], v["sbp"], v["dia"], v["temp"], v.get("st", 0.0))
        pt += extra
        if pad_to > len(pt):
            pt += b"\x00" * (pad_to - len(pt))
        ct = aead_for(self.k_e).seal(nonce_of(self.epoch, self.seq), pt, hdr)
        if self.kt3 is not None:
            self._attest_update(v, hdr + ct, t_us)
        return hdr + ct

    # -- self-healing re-key (post-compromise security): a fresh DHKEM(X25519) encapsulation to the edge's
    #    certified key is mixed into the epoch key; authenticated with the long-term K_D, so an attacker
    #    who has stolen only the session/epoch key can neither forge nor follow the heal
    def heal_request(self, t_us: int | None = None) -> bytes:
        t_us = t_us or now_us()
        ct, ss = C.kem_encaps(self.edge_ek)
        self._heal_ss = ss
        hdr = HDR.pack(HEAL, self.pid, self.epoch, self.seq, t_us)
        return hdr + ct + C.hmac256(self.kd, hdr + ct)

    def heal_finish(self, ack: bytes) -> bool:
        k_new = heal_key(self.k_e, self._heal_ss, self.epoch + 1)
        if ack is None or not C.ct_eq(ack[1:33], C.hmac256(k_new, b"heal-ack" + struct.pack(">I", self.epoch + 1))):
            return False
        self.k_e, self.epoch, self.seq, self._heal_ss = k_new, self.epoch + 1, 0, None   # old key erased
        return True

    # -- attestation to T3 (detects a compromised edge that drops or fabricates escalations)
    def _attest_update(self, v: dict, frame: bytes, t_us: int):
        w = int(t_us / 1e6 // ATT_WIN)
        if self.att_w is None:
            self.att_w = w
        lvl = self.esc.step(v)
        self.att_n += 1
        self.att_lvl = max(self.att_lvl, lvl or 0)
        self.att_dg = C.sha256(self.att_dg + C.sha256(frame))

    def attest_due(self, t_us: int) -> bool:
        return self.att_w is not None and int(t_us / 1e6 // ATT_WIN) > self.att_w

    def attest(self) -> bytes:
        body = ATT.pack(ATTEST, self.pid, self.att_w, min(self.att_n, 65535), self.att_lvl, self.att_dg,
                        bytes(self.att_hist))
        m = body + C.hmac256(self.kt3, body)
        # the level of this window travels again in the next ATT_HIST attestations, so dropping one
        # attestation does not hide the window from T3
        self.att_hist = [self.att_lvl] + self.att_hist[:-1]
        self.att_w, self.att_n, self.att_lvl = self.att_w + 1, 0, 0
        return m


# ============================================================================= edge fog (tier 1)
@dataclass
class DevState:
    kd: bytes
    k_e: bytes | None = None
    k_prev: bytes | None = None
    epoch: int = 0
    max_seq: int = 0
    seen: set = field(default_factory=set)
    prev_seen: set = field(default_factory=set)   # replay window of the previous epoch (kept with k_prev)
    prev_max: int = 0
    prev_v: dict | None = None
    esc: Escalator | None = None
    extra: bytes = b""
    susp: list = field(default_factory=list)   # recent plausibility outcomes (integrity suspicion)
    suspect: bool = False
    susp_n: int = 0                             # running count of implausible readings in the window
    src: object = None                          # ingress identity bound to the session (by ADM or REBIND)
    chan_fail: int = 0                          # crypto failures arriving from the bound ingress (on-path attacker)
    ing_bucket: object = None                   # pre-authentication bucket of the bound ingress (no penalty)
    sess_bucket: object = None                  # post-authentication bucket of the session (trust decisions)
    ing_drops: int = 0
    chan_alarm_t: float | None = None           # time of the first channel alarm
    win_n: dict = field(default_factory=dict)   # attestation window -> readings accepted (reported to T3)


class EdgeFog:
    def __init__(self, fog_id: bytes, policy: ForwardingPolicy | None = None, trust: TrustPolicy | None = None,
                 admission: AdmissionPolicy | None = None, epoch_len: float = 60.0):
        self.id = fog_id
        self.ek, self.dk = C.kem_keygen()          # static DHKEM(X25519) key (certified by the TA)
        self.sig_pk, self.sig_sk = C.sig_keygen()  # Ed25519 key for alerts / F2F
        self.pol = policy or ForwardingPolicy()
        self.trust = TrustManager(trust)
        self.guard = SourceGuard(admission)
        self.plaus = PlausibilityChecker()
        self.epoch_len = epoch_len
        self.registry: dict[bytes, bytes] = {}    # PID -> K_D (registration records stay at the fog)
        self.dev: dict[bytes, DevState] = {}
        self.revoked: set[bytes] = set()
        self.rev_version = 0
        self.nonce_cache: dict[bytes, float] = {}
        self.ack_cache: dict[bytes, tuple] = {}   # Nd -> (ingress id, ACK): a duplicate ADM is answered, not charged
        self.stats = {"adm_ok": 0, "adm_fail": 0, "tag_fail": 0, "replay": 0, "rate_drop": 0, "plaus": 0,
                      "accepted": 0, "blocked_drop": 0, "quarantined_drop": 0}
        self.summaries: dict[bytes, list] = {}

    def register(self, pid: bytes, kd: bytes):
        self.registry[pid] = kd

    # -- admission
    def handle_admission(self, msg: bytes, src, t: float) -> bytes | None:
        if not self.guard.admit(src, t, authenticated=False):
            self.stats["blocked_drop"] += 1
            return None
        body, mu = msg[1:-32], msg[-32:]
        pid, nd, t_us = body[:8], body[8:24], struct.unpack(">Q", body[24:32])[0]
        claim, ct = body[32:32 + ING_LEN], body[32 + ING_LEN:]
        ing = ingress_of(src)
        cached = self.ack_cache.get(nd)
        if cached is not None and cached[0] == ingress_id(ing) and abs(t - t_us / 1e6) <= DELTA_T:
            self.stats["adm_dup"] = self.stats.get("adm_dup", 0) + 1
            return cached[1]                       # duplicate of an accepted request from the same ingress
        kd = self.registry.get(pid)
        fresh = abs(t - t_us / 1e6) <= DELTA_T and nd not in self.nonce_cache
        if kd is None or pid in self.revoked or not fresh or not C.ct_eq(mu, C.hmac256(kd, body)):
            self.stats["adm_fail"] += 1
            self.guard.note_failure(src, t)
            return None
        if not C.ct_eq(claim, ingress_id(ing)):
            # a genuine request delivered from another ingress (copied and front-run): it binds nothing,
            # consumes no nonce and is charged to the ingress it arrived on
            self.stats["adm_ingress_mismatch"] = self.stats.get("adm_ingress_mismatch", 0) + 1
            self.guard.note_failure(src, t)
            return None
        self.nonce_cache[nd] = t
        ss = C.kem_decaps(self.dk, ct)
        nf = C.rand(16)
        k0 = C.hkdf(ss + kd, b"HSFA-session" + nd + nf)
        self.dev[pid] = DevState(kd=kd, k_e=k0, esc=Escalator(self.pol), src=ing)
        self.trust.get(pid)
        self.guard.clear(src)                     # a successful admission discards earlier failure evidence
        self.guard.clear(ing)
        self.stats["adm_ok"] += 1
        ack = bytes([ADM_ACK]) + nf + C.hmac256(k0, b"ack" + nd + nf)
        self.ack_cache[nd] = (ingress_id(ing), ack)
        if len(self.ack_cache) > 50000:
            self.ack_cache.clear()
        return ack

    def _epoch_key(self, st: DevState, epoch: int):
        if epoch > st.epoch:
            k = st.k_e
            for i in range(st.epoch + 1, epoch + 1):
                k = C.hkdf(k, b"HSFA-epoch" + struct.pack(">I", i))
            return k
        if epoch == st.epoch - 1:
            return st.k_prev
        return st.k_e

    def _fresh(self, st: DevState, epoch: int, seq: int, t_us: int, t: float) -> bool:
        return not (abs(t - t_us / 1e6) > DELTA_T or (epoch == st.epoch and (seq in st.seen or seq + REPLAY_WIN < st.max_seq))
                    or (epoch == st.epoch - 1 and (seq in st.prev_seen or seq + REPLAY_WIN < st.prev_max))
                    or epoch < st.epoch - 1)

    def _accept_seq(self, st: DevState, epoch: int, seq: int, key: bytes):
        if epoch > st.epoch:
            st.prev_seen, st.prev_max = (st.seen, st.max_seq) if epoch == st.epoch + 1 else (set(), 0)
            st.k_prev, st.k_e, st.epoch, st.max_seq, st.seen = st.k_e, key, epoch, 0, set()
        if epoch == st.epoch - 1:              # a late frame of the previous epoch is accepted at most once
            st.prev_seen.add(seq)
            st.prev_max = max(st.prev_max, seq)
            return
        if epoch == st.epoch:
            st.seen.add(seq)
            if len(st.seen) > 4 * REPLAY_WIN:
                st.seen = {s for s in st.seen if s + REPLAY_WIN >= st.max_seq}
            st.max_seq = max(st.max_seq, seq)

    # -- data path; returns (verdict, reading or None, escalation level or None)
    def handle_data(self, msg: bytes, src, t: float):
        typ, pid, epoch, seq, t_us = HDR.unpack_from(msg)
        if pid in self.revoked:
            self.stats["blocked_drop"] += 1
            return "revoked", None, None
        st = self.dev.get(pid)
        if st is None:
            self.guard.note_failure(src, t)
            self.stats["blocked_drop"] += 1
            return "no_session", None, None
        ts = self.trust.get(pid)
        if ts.state in (TRUST_QUARANTINED, TRUST_REVOKED):
            self.stats["quarantined_drop"] += 1
            return "quarantined", None, None
        p = self.guard.pol
        bound = ingress_of(src) == st.src
        # (1) pre-authentication filter, keyed by the ingress identity; it never changes the device's trust
        if bound:
            if st.ing_bucket is None:
                st.ing_bucket = TokenBucket(p.ingress_rate, p.ingress_burst, t)
            if not st.ing_bucket.allow(t):
                st.ing_drops += 1
                self.stats["ingress_drop"] = self.stats.get("ingress_drop", 0) + 1
                return "ingress_rate", None, None
        elif not self.guard.admit(src, t, authenticated=False, kind="data"):
            self.stats["rate_drop"] += 1
            return "rate", None, None
        # (2) freshness and replay window, before any decryption
        if not self._fresh(st, epoch, seq, t_us, t):
            self.stats["replay"] += 1
            self._crypto_failure(st, src, t)
            return "replay", None, None
        # (3) authentication under the session's epoch key
        key = self._epoch_key(st, epoch)
        try:
            pt = aead_for(key).open(nonce_of(epoch, seq), msg[HDR.size:], msg[:HDR.size])
        except (InvalidTag, TypeError):
            self.stats["tag_fail"] += 1
            self._crypto_failure(st, src, t)
            return "tag", None, None
        if not bound:
            # a genuine frame seen on an ingress the session is not bound to (copied and re-injected, or a
            # device that roamed without REBIND): not accepted, the sequence number is not consumed
            self.stats["unbound_valid"] = self.stats.get("unbound_valid", 0) + 1
            self.guard.note_failure(src, t)
            return "unbound", None, None
        self._accept_seq(st, epoch, seq, key)
        # (4) post-authentication session bucket: only frames that verified under the session key count,
        #     so exceeding it is misbehaviour of the key holder itself
        if st.sess_bucket is None:
            st.sess_bucket = TokenBucket(p.session_rate, p.session_burst, t)
        if not st.sess_bucket.allow(t):
            self.stats["rate_drop"] += 1
            self.trust.bad(pid, "rate")
            return "rate", None, None
        w = int(t_us / 1e6 // ATT_WIN)
        st.win_n[w] = st.win_n.get(w, 0) + 1
        if len(st.win_n) > 64:
            for k in sorted(st.win_n)[:-32]:
                del st.win_n[k]
        hr, pr, spo2, rr, sbp, dia, temp, stv = READING.unpack_from(pt)
        st.extra = pt[READING.size:]
        v = dict(hr=hr, pr=pr, spo2=spo2, rr=rr, sbp=sbp, dia=dia, temp=temp, st=stv)
        # clinical-content checks never quarantine a patient monitor; they raise an integrity
        # suspicion that marks escalations as "unverified" for the clinician (HR/PR mismatch is a
        # data-quality flag only)
        bad = [b for b in self.plaus.check(v, st.prev_v) if b != "hr_pr_mismatch"]
        b1 = 1 if bad else 0
        st.susp.append(b1)
        st.susp_n += b1
        if len(st.susp) > SUSP_WIN:
            st.susp_n -= st.susp.pop(0)
        st.suspect = st.susp_n >= SUSP_K
        if bad:
            self.stats["plaus"] += 1
        self.trust.good(pid)
        st.prev_v = v
        lvl = st.esc.step(v)
        self.summaries.setdefault(pid, []).append(v)
        self.stats["accepted"] += 1
        return "ok", v, lvl

    # -- roaming: an authenticated REBIND naming the observed ingress moves the binding
    def handle_rebind(self, msg: bytes, src, t: float) -> bool:
        typ, pid, epoch, seq, t_us = HDR.unpack_from(msg)
        st = self.dev.get(pid)
        if st is None or pid in self.revoked or len(msg) != HDR.size + ING_LEN + 32:
            self.guard.note_failure(src, t)
            return False
        hdr, claim, mac = msg[:HDR.size], msg[HDR.size:HDR.size + ING_LEN], msg[HDR.size + ING_LEN:]
        if not self._fresh(st, epoch, seq, t_us, t):
            self._crypto_failure(st, src, t)
            return False
        key = self._epoch_key(st, epoch)
        if key is None or not C.ct_eq(mac, C.hmac256(key, hdr + claim)):
            self._crypto_failure(st, src, t)
            return False
        ing = ingress_of(src)
        if not C.ct_eq(claim, ingress_id(ing)):
            self.stats["rebind_mismatch"] = self.stats.get("rebind_mismatch", 0) + 1
            self.guard.note_failure(src, t)
            return False
        self._accept_seq(st, epoch, seq, key)
        st.src, st.ing_bucket, st.chan_fail = ing, None, 0
        self.guard.clear(ing)
        self.stats["rebind"] = self.stats.get("rebind", 0) + 1
        return True

    def handle_heal(self, msg: bytes, src, t: float) -> bytes | None:
        typ, pid, epoch, seq, t_us = HDR.unpack_from(msg)
        st = self.dev.get(pid)
        if st is None or pid in self.revoked:
            self.guard.note_failure(src, t)
            return None
        if ingress_of(src) != st.src:             # a heal is accepted only on the bound ingress
            self.guard.note_failure(src, t)
            self.stats["heal_fail"] = self.stats.get("heal_fail", 0) + 1
            return None
        ct, mu = msg[HDR.size:-32], msg[-32:]
        if abs(t - t_us / 1e6) > DELTA_T or epoch != st.epoch or not C.ct_eq(mu, C.hmac256(st.kd, msg[:-32])):
            self.stats["heal_fail"] = self.stats.get("heal_fail", 0) + 1
            self._crypto_failure(st, src, t)
            return None
        ss = C.kem_decaps(self.dk, ct)
        k_new = heal_key(st.k_e, ss, epoch + 1)
        st.prev_seen, st.prev_max = st.seen, st.max_seq
        st.k_prev, st.k_e, st.epoch, st.max_seq, st.seen = st.k_e, k_new, epoch + 1, 0, set()
        self.stats["heals"] = self.stats.get("heals", 0) + 1
        return bytes([HEAL_ACK]) + C.hmac256(k_new, b"heal-ack" + struct.pack(">I", epoch + 1))

    def _crypto_failure(self, st: DevState, src, t: float):
        """A failed tag or a replay proves the sender does not hold the device's current key, so the
        evidence is charged to the ingress identity, never to the device's trust (no DoS-by-replay).
        Failures on the device's own bound ingress indicate an on-path or cloning attacker: they raise a
        channel alarm (reported to T3) but neither block the ingress nor touch the device's trust."""
        if ingress_of(src) == st.src:
            st.chan_fail += 1
            self.stats["channel_alarm"] = self.stats.get("channel_alarm", 0) + 1
            if st.chan_fail >= self.guard.pol.chan_alarm_k and st.chan_alarm_t is None:
                st.chan_alarm_t = t
        else:
            self.guard.note_failure(src, t)

    def window_counts(self, pid: bytes) -> dict:
        """Readings accepted per attestation window (sent to T3 with the summaries, for the delivery audit)."""
        st = self.dev.get(pid)
        return dict(st.win_n) if st else {}

    # -- escalation messages
    def make_alert(self, pid: bytes, v: dict, level: int, t_us: int) -> bytes:
        body = struct.pack(">B8s8sBQ", ALERT, self.id, pid, level, t_us) + READING.pack(
            v["hr"], v["pr"], v["spo2"], v["rr"], v["sbp"], v["dia"], v["temp"], v.get("st", 0.0))
        return body + C.sig_sign(self.sig_sk, body)

    def make_summary(self) -> bytes:
        rows = []
        for pid, vs in self.summaries.items():
            if not vs:
                continue
            agg = []
            for k in ("hr", "spo2", "rr", "sbp"):
                xs = [x[k] for x in vs if x[k] > 0] or [0.0]
                agg += [min(xs), sum(xs) / len(xs), max(xs)]
            # fixed point, 0.01 resolution (lossless at the precision of bedside monitors): 8 + 24 bytes
            rows.append(pid + struct.pack(">12H", *(min(65535, max(0, int(round(a * 100)))) for a in agg)))
        self.summaries = {}
        return b"".join(rows)

    # -- revocation
    def apply_revocation(self, msg: bytes, core_pk: bytes) -> bool:
        body, sig = msg[:-C.SIG_LEN], msg[-C.SIG_LEN:]
        if not C.sig_verify(core_pk, body, sig):
            return False
        ver, n = struct.unpack_from(">IH", body, 1)
        if ver <= self.rev_version:
            return False
        ids = [body[7 + 8 * i: 15 + 8 * i] for i in range(n)]
        self.revoked.update(ids)
        for i in ids:
            self.dev.pop(i, None)
        self.rev_version = ver
        return True


# ============================================================================= F2F hop (T1<->T2<->T3)
class CloudReceiver:
    """Per-reading receive path of a cloud (or any non-HSFA) collector, written with the same code
    conventions as EdgeFog.handle_data so that both are measured on equal terms: record parsing, a
    TLS-style monotonic record counter, AEAD under the session key, unpacking, plausibility, NEWS2 and
    storage. It has no source guard, no replay window, no epoch ratchet and no trust bookkeeping."""

    def __init__(self, pol: ForwardingPolicy | None = None):
        self.pol = pol or ForwardingPolicy()
        self.plaus = PlausibilityChecker()
        self.sess: dict = {}
        self.store: dict = {}

    def add_session(self, pid: bytes, key: bytes):
        self.sess[pid] = {"aead": C.AEAD(key), "seq": 0, "esc": Escalator(self.pol), "prev": None}

    def handle(self, msg: bytes):
        typ, pid, epoch, seq, t_us = HDR.unpack_from(msg)
        s = self.sess.get(pid)
        if s is None or seq <= s["seq"]:
            return "reject", None, None
        pt = s["aead"].open(nonce_of(epoch, seq), msg[HDR.size:], msg[:HDR.size])
        s["seq"] = seq
        hr, pr, spo2, rr, sbp, dia, temp, stv = READING.unpack_from(pt)
        v = dict(hr=hr, pr=pr, spo2=spo2, rr=rr, sbp=sbp, dia=dia, temp=temp, st=stv)
        self.plaus.check(v, s["prev"])
        s["prev"] = v
        lvl = s["esc"].step(v)
        self.store.setdefault(pid, []).append(v)
        return "ok", v, lvl


class Hop:
    """Authenticated channel between two fog tiers (AES-256-GCM with a per-direction counter nonce).
    The session key ks comes from the fog-to-fog handshake below (F2FInitiator/F2FResponder).
    With a role ("I" initiator / "R" responder) each direction gets its own key, so the two ends never
    reuse a (key, nonce) pair; the receiver rejects any counter it has already seen (replay / reordering)."""

    def __init__(self, key: bytes | None = None, role: str | None = None):
        self.key = key or C.rand(32)
        if role is None:                          # single key, loopback use (benchmarks, tests)
            k_tx = k_rx = self.key
        else:
            k = C.hkdf(self.key, b"HSFA-HOP-DIR", 64)
            k_tx, k_rx = (k[:32], k[32:]) if role == "I" else (k[32:], k[:32])
        self.tx, self.rx = C.AEAD(k_tx), C.AEAD(k_rx)
        self.aead = self.tx
        self.ctr = 0
        self.rx_max = 0

    def seal(self, body: bytes) -> bytes:
        self.ctr += 1
        n = struct.pack(">IQ", 0xF2F, self.ctr)
        return n + self.tx.seal(n, body, b"F2F")

    def open(self, msg: bytes, check_replay: bool = True) -> bytes:
        ctr = struct.unpack_from(">IQ", msg)[1]
        if check_replay and ctr <= self.rx_max:
            raise ValueError("F2F replay")
        pt = self.rx.open(msg[:12], msg[12:], b"F2F")
        if check_replay:
            self.rx_max = ctr
        return pt


# ============================================================================= fog-to-fog authentication
# Fog nodes (T1, T2, T3 and the cloud collector) are certified offline by the hospital registration
# authority (TA) with an Ed25519 certificate binding (fog id, tier, expiry, Ed25519 public key).
# Session keys are established with a three-message, signed-ephemeral-KEM handshake:
#   M1  I -> R : "F2F1" | cert_I | ek_eph (DHKEM(X25519)) | n_I
#   M2  R -> I : "F2F2" | cert_R | ct = Encaps(ek_eph) | n_R | Sig_R("R" | th) | HMAC_kc("R" | th)
#   M3  I -> R : Sig_I("I" | th) | HMAC_kc("I" | th)
# with th = SHA-256(M1 | M2 body) and (kc, ks) = HKDF(ss, "HSFA-F2F" | th). Both sides check the peer
# certificate (TA signature, expiry, revocation list, permitted tier pair) before using it. The ephemeral
# DHKEM(X25519) key is erased after M2, so recorded sessions stay secret if long-term keys leak later.
CERT = struct.Struct(">4s8sBI")             # magic, fog id, tier, expiry (unix s)
F2F_TIERS = {(1, 2), (2, 1), (2, 3), (3, 2), (1, 3), (3, 1), (3, 4), (4, 3)}   # 1-3: fallback when T2 fails
F2F_N = 16


class FogTA:
    """Hospital registration authority for fog nodes (offline). Issues Ed25519 certificates."""

    def __init__(self):
        self.pk, self.sk = C.sig_keygen()

    def issue(self, fid: bytes, tier: int, spk: bytes, expiry: int) -> bytes:
        body = CERT.pack(b"FCRT", fid, tier, expiry) + spk
        return body + C.sig_sign(self.sk, body)


CERT_LEN = CERT.size + C.SIG_PK + C.SIG_LEN


def cert_parse(cert: bytes):
    mg, fid, tier, exp = CERT.unpack_from(cert)
    spk = cert[CERT.size:CERT.size + C.SIG_PK]
    return mg, fid, tier, exp, spk, cert[:CERT.size + C.SIG_PK], cert[CERT.size + C.SIG_PK:]


def cert_check(ta_pk: bytes, cert: bytes, now: float, revoked: set, my_tier: int):
    """Returns (fid, tier, spk) if the certificate is valid for a session with a node of my_tier, else None."""
    if len(cert) != CERT_LEN:
        return None
    mg, fid, tier, exp, spk, body, sig = cert_parse(cert)
    if mg != b"FCRT" or exp < now or fid in revoked or (my_tier, tier) not in F2F_TIERS:
        return None
    if not C.sig_verify(ta_pk, body, sig):
        return None
    return fid, tier, spk


class FogIdentity:
    def __init__(self, ta: FogTA, fid: bytes, tier: int, expiry: int | None = None, keys=None):
        self.fid, self.tier = fid, tier
        self.spk, self.ssk = keys if keys is not None else C.sig_keygen()
        self.cert = ta.issue(fid, tier, self.spk, expiry if expiry is not None else int(time.time()) + 365 * 86400)
        self.ta_pk = ta.pk


def _f2f_keys(ss: bytes, th: bytes):
    k = C.hkdf(ss, b"HSFA-F2F" + th, 64)
    return k[:32], k[32:]


class F2FInitiator:
    def __init__(self, me: FogIdentity, revoked: set | None = None):
        self.me, self.revoked = me, revoked if revoked is not None else set()
        self.ek = self.dk = self.m1 = None
        self.peer = None

    def start(self) -> bytes:
        self.ek, self.dk = C.kem_keygen()
        self.m1 = b"F2F1" + self.me.cert + self.ek + C.rand(F2F_N)
        return self.m1

    def finish(self, m2: bytes, now: float | None = None):
        """Returns (M3, Hop) or None if the responder is not authentic."""
        now = time.time() if now is None else now
        try:
            if self.dk is None or m2[:4] != b"F2F2":
                return None
            o = 4
            cert = m2[o:o + CERT_LEN]; o += CERT_LEN
            ct = m2[o:o + C.KEM_CT]; o += C.KEM_CT
            o += F2F_N
            body = m2[:o]
            sig, tag = m2[o:o + C.SIG_LEN], m2[o + C.SIG_LEN:]
            peer = cert_check(self.me.ta_pk, cert, now, self.revoked, self.me.tier)
            if peer is None:
                return None
            th = C.sha256(self.m1 + body)
            if not C.sig_verify(peer[2], b"R" + th, sig):
                return None
            ss = C.kem_decaps(self.dk, ct)
            kc, ks = _f2f_keys(ss, th)
            if not C.ct_eq(tag, C.hmac256(kc, b"R" + th)):
                return None
        finally:
            self.dk = None                       # ephemeral key erased (forward secrecy)
        self.peer = peer
        m3 = C.sig_sign(self.me.ssk, b"I" + th) + C.hmac256(kc, b"I" + th)
        return m3, Hop(ks, "I")


class F2FResponder:
    def __init__(self, me: FogIdentity, revoked: set | None = None):
        self.me, self.revoked = me, revoked if revoked is not None else set()
        self.seen: set = set()                   # initiator nonces already answered (replay cache)
        self.pending: dict = {}

    def respond(self, m1: bytes, now: float | None = None):
        """Returns (handle, M2) or None."""
        now = time.time() if now is None else now
        if m1[:4] != b"F2F1" or len(m1) != 4 + CERT_LEN + C.KEM_PK + F2F_N:
            return None
        cert = m1[4:4 + CERT_LEN]
        ek = m1[4 + CERT_LEN:4 + CERT_LEN + C.KEM_PK]
        n_i = m1[-F2F_N:]
        if n_i in self.seen:
            return None
        peer = cert_check(self.me.ta_pk, cert, now, self.revoked, self.me.tier)
        if peer is None:
            return None
        self.seen.add(n_i)
        ct, ss = C.kem_encaps(ek)
        body = b"F2F2" + self.me.cert + ct + C.rand(F2F_N)
        th = C.sha256(m1 + body)
        kc, ks = _f2f_keys(ss, th)
        h = C.sha256(th)[:8]
        self.pending[h] = (peer, th, kc, ks)
        return h, body + C.sig_sign(self.me.ssk, b"R" + th) + C.hmac256(kc, b"R" + th)

    def finish(self, h: bytes, m3: bytes):
        """Returns (peer fid, peer tier, Hop) or None if the initiator is not authentic."""
        rec = self.pending.pop(h, None)
        if rec is None:
            return None
        peer, th, kc, ks = rec
        sig, tag = m3[:C.SIG_LEN], m3[C.SIG_LEN:]
        if not (C.sig_verify(peer[2], b"I" + th, sig) and C.ct_eq(tag, C.hmac256(kc, b"I" + th))):
            return None
        return peer[0], peer[1], Hop(ks, "R")


def f2f_handshake(ini: F2FInitiator, rsp: F2FResponder, now: float | None = None):
    """In-process helper: runs the three messages and returns (hop_initiator, hop_responder) or None."""
    r = rsp.respond(ini.start(), now)
    if r is None:
        return None
    h, m2 = r
    f = ini.finish(m2, now)
    if f is None:
        return None
    m3, hop_i = f
    g = rsp.finish(h, m3)
    if g is None:
        return None
    return hop_i, g[2]


# ============================================================================= core fog (tier 3)
class CoreFog:
    def __init__(self):
        self.sig_pk, self.sig_sk = C.sig_keygen()
        self.version = 0
        self.edge_pks: dict[bytes, bytes] = {}
        self.kt3: dict[bytes, bytes] = {}        # PID -> K_T3 (from the registration authority)
        self.att: dict[bytes, dict] = {}          # PID -> {window: (count, level, digest, t_rx)}
        self.alerts_rx: dict[bytes, list] = {}    # PID -> [(t_alert_s, level)]
        self.incidents: list = []
        self.t_reg: dict[bytes, float] = {}
        self.silent_open: set = set()
        self.hist: dict[bytes, dict] = {}         # PID -> {window: level} learnt from later attestations
        self.edge_n: dict[bytes, dict] = {}       # PID -> {window: readings the edge reports as accepted}
        self.kd_escrow: dict[bytes, bytes] = {}   # PID -> current K_D (T3 is trusted; used for fail-over)
        self.att_gaps = 0                          # windows known only from a later attestation
        self.edge_upto: dict[bytes, int] = {}     # PID -> last window covered by the edge's count report

    def register_device(self, pid: bytes, kt3: bytes, t: float | None = None, kd: bytes | None = None):
        self.kt3[pid] = kt3
        self.t_reg[pid] = time.time() if t is None else t
        if kd is not None:
            self.kd_escrow[pid] = kd

    def rekey_device(self, pid: bytes):
        """After the home edge is revoked: a fresh K_D for the device. Returns (K_D' for the sibling edge, sent
        over the authenticated fog-to-fog session; KD_WRAP for the device, readable only with K_T3), so the
        revoked edge's copy of the old K_D becomes useless."""
        kd_new = C.rand(32)
        self.kd_escrow[pid] = kd_new
        n = C.rand(12)
        return kd_new, n + C.AEAD(self.kt3[pid]).seal(n, kd_new, b"HSFA-KD" + pid)

    def note_edge_counts(self, pid: bytes, counts: dict, upto_w: int):
        """The edge reports how many readings of `pid` it accepted in each attestation window up to upto_w."""
        self.edge_n.setdefault(pid, {}).update(counts)
        self.edge_upto[pid] = max(self.edge_upto.get(pid, -1), upto_w)

    def handle_attest(self, msg: bytes, t: float) -> bool:
        body, mu = msg[:ATT.size], msg[ATT.size:]
        typ, pid, w, n, lvl, dg, hist = ATT.unpack(body)
        k = self.kt3.get(pid)
        if k is None or not C.ct_eq(mu, C.hmac256(k, body)):
            return False
        rec = self.att.setdefault(pid, {})
        if w in rec:                              # replayed window
            return False
        rec[w] = (n, lvl, dg, t)
        hs = self.hist.setdefault(pid, {})
        for i, h in enumerate(hist):              # levels of earlier windows: recovers dropped attestations
            ww = w - 1 - i
            if h != 0xFF and ww not in rec and ww not in hs:
                hs[ww] = h
                self.att_gaps += 1
        self.silent_open.discard(pid)
        return True

    def note_alert(self, msg: bytes) -> bool:
        if not self.verify_alert(msg):
            return False
        _, eid, pid, lvl, t_us = struct.unpack_from(">B8s8sBQ", msg)
        self.alerts_rx.setdefault(pid, []).append((t_us / 1e6, lvl))
        return True

    def audit(self, t: float, grace: float = 2.0) -> list:
        """Cross-check the edge's escalations against what each device attested.
        Returns new incidents: ('silent', pid, w) - attestations stopped (edge drops or is down);
        ('suppressed', pid, w) - device reached an escalation level but no alert arrived;
        ('fabricated', pid, t_alert) - an alert for a window in which the device reported no such level;
        ('dropped', pid, w) - the edge accepted clearly fewer readings than the device sent in window w."""
        new = []
        wnow = int(t // ATT_WIN)
        for pid in self.kt3:
            rec = self.att.get(pid, {})
            last = max(rec) if rec else None
            # silent: three consecutive windows without any attestation (one lost attestation is recovered
            # from the level history of the next one and is not an incident)
            overdue = (last is None and t - self.t_reg.get(pid, t) > 3.5 * ATT_WIN) or \
                      (last is not None and last < wnow - 3)
            if overdue and pid not in self.silent_open:      # one incident per silent period
                self.silent_open.add(pid)
                new.append(("silent", pid, wnow))
            als = self.alerts_rx.get(pid, [])
            # delivery audit: readings the device sent in a window vs. readings the edge reports as accepted.
            # A shortfall means the readings did not reach the edge (on-path or access-network attack, or an
            # edge that admits dropping them): the window is reported as 'dropped' (device reassigned, operator
            # alarm) and is not counted as suppression by the edge.
            en, upto = self.edge_n.get(pid, {}), self.edge_upto.get(pid, -1)
            dropped_w = set()
            for w, v in rec.items():
                if w <= upto and t > (w + 1) * ATT_WIN + grace and v[0] - en.get(w, 0) > max(2, 0.1 * v[0]):
                    dropped_w.add(w)
                    key = ("dropped", pid, w)
                    if key not in self.incidents and key not in new:
                        new.append(key)
            levels = {w: v[1] for w, v in rec.items()}
            for w, h in self.hist.get(pid, {}).items():
                levels.setdefault(w, h)
            for w, lvl in levels.items():
                if w in dropped_w:
                    continue
                if lvl >= URGENT and w not in rec and w <= upto and en.get(w, 0) == 0 and t > (w + 1) * ATT_WIN + grace:
                    # the window is known only from a later attestation and the edge received none of its readings:
                    # frames and attestation were lost before the edge (e.g. an access-point blackout), which is a
                    # delivery loss, not a suppression by the edge (fabrication checks are unaffected)
                    key = ("dropped", pid, w)
                    if key not in self.incidents and key not in new:
                        new.append(key)
                    continue
                if lvl >= URGENT and t > (w + 1) * ATT_WIN + grace:
                    ok = any(w * ATT_WIN - grace <= ta <= (w + 1) * ATT_WIN + grace and la >= URGENT for ta, la in als)
                    key = ("suppressed", pid, w)
                    if not ok and key not in self.incidents and key not in new:
                        new.append(key)
            for ta, la in als:
                w = int(ta // ATT_WIN)
                if w in dropped_w or (w - 1) in dropped_w:   # the edge saw a different reading sequence
                    continue
                if w in levels and levels[w] < la:
                    key = ("fabricated", pid, ta)
                    if key not in self.incidents and key not in new:
                        new.append(key)
        self.incidents += new
        return new

    def revocation(self, ids: list[bytes]) -> bytes:
        self.version += 1
        body = struct.pack(">BIH", REVOKE, self.version, len(ids)) + b"".join(ids)
        return body + C.sig_sign(self.sig_sk, body)

    def verify_alert(self, msg: bytes) -> bool:
        body, sig = msg[:-C.SIG_LEN], msg[-C.SIG_LEN:]
        edge_id = body[1:9]
        pk = self.edge_pks.get(edge_id)
        return pk is not None and C.sig_verify(pk, body, sig)
