"""Clinical and security decision logic of HSFA-ES (shared by the prototype and the simulator).

Everything here is deterministic, dataset-driven and independent of timing, so the same
code is executed in the networked prototype and inside the discrete-event simulator.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

# ----------------------------------------------------------------------------- NEWS2
# Royal College of Physicians, NEWS2 (2017). Temperature is excluded because the WUSTL
# EHMS temperature channel is a skin/ambient probe (23.6-29.2 C), and consciousness /
# supplemental O2 are not recorded, so they contribute 0.


def news2_parts(rr: float, spo2: float, sbp: float, hr: float) -> dict:
    p = {}
    if rr > 0:
        p["rr"] = 3 if rr <= 8 else 1 if rr <= 11 else 0 if rr <= 20 else 2 if rr <= 24 else 3
    if spo2 > 0:
        p["spo2"] = 3 if spo2 <= 91 else 2 if spo2 <= 93 else 1 if spo2 <= 95 else 0
    if sbp > 0:
        p["sbp"] = 3 if sbp <= 90 else 2 if sbp <= 100 else 1 if sbp <= 110 else 0 if sbp <= 219 else 3
    if hr > 0:
        p["hr"] = 3 if hr <= 40 else 1 if hr <= 50 else 0 if hr <= 90 else 1 if hr <= 110 else 2 if hr <= 130 else 3
    return p


ROUTINE, LOW, URGENT, EMERGENCY = 0, 1, 2, 3
LEVEL_NAME = {ROUTINE: "routine", LOW: "low", URGENT: "urgent", EMERGENCY: "emergency"}


@dataclass
class ForwardingPolicy:
    """Clinically-aware conditional forwarding (NEWS2 escalation bands).

    urgent_at / emergency_at: aggregate-score thresholds; red_flag: escalate a single
    parameter scoring 3 to URGENT; persistence: consecutive readings required before an
    escalation is raised (artefact suppression); hr_only: legacy single-threshold rule
    (HR > hr_threshold), kept for the sensitivity study and for the original HSFA-ES v1.
    """

    urgent_at: int = 5
    emergency_at: int = 7
    red_flag: bool = True
    persistence: int = 3
    hr_only: bool = False
    hr_threshold: float = 100.0
    spo2_threshold: float = 0.0     # >0: also escalate when 0 < SpO2 < spo2_threshold (Islam'25 rule)

    def level(self, v: dict) -> int:
        if self.hr_only:
            hit = v["hr"] > self.hr_threshold or (self.spo2_threshold > 0 and 0 < v["spo2"] < self.spo2_threshold)
            return URGENT if hit else ROUTINE
        p = news2_parts(v["rr"], v["spo2"], v["sbp"], v["hr"])
        s = sum(p.values())
        if s >= self.emergency_at:
            return EMERGENCY
        if s >= self.urgent_at or (self.red_flag and any(x == 3 for x in p.values())):
            return URGENT
        return LOW if s > 0 else ROUTINE


class Escalator:
    """Per-device persistence filter: emits an escalation once the level has been held
    for `persistence` consecutive readings, and re-arms when the patient returns below it."""

    __slots__ = ("pol", "hist", "active")

    def __init__(self, pol: ForwardingPolicy):
        self.pol = pol
        self.hist = deque(maxlen=max(1, pol.persistence))
        self.active = ROUTINE

    def step(self, v: dict) -> int | None:
        lv = self.pol.level(v)
        self.hist.append(lv)
        held = min(self.hist) if len(self.hist) == self.hist.maxlen else ROUTINE
        if held >= URGENT and held > self.active:
            self.active = held
            return held
        if held < URGENT:
            self.active = ROUTINE
        return None


# ----------------------------------------------------------------------------- plausibility
@dataclass
class PlausibilityChecker:
    """Physiological range, rate-of-change and cross-channel consistency checks used to
    detect manipulated readings that carry valid cryptographic tags (compromised device)."""

    max_dhr: float = 25.0      # bpm between consecutive 1-s readings
    max_dspo2: float = 4.0     # % between consecutive readings
    max_drr: float = 12.0      # breaths/min between consecutive readings
    max_hr_pr_gap: float = 15.0  # |ECG heart rate - PPG pulse rate|

    def check(self, v: dict, prev: dict | None) -> list[str]:
        bad = []
        if not (20 <= v["hr"] <= 250) and v["hr"] != 0:
            bad.append("hr_range")
        if not (50 <= v["spo2"] <= 100) and v["spo2"] != 0:
            bad.append("spo2_range")
        if v["rr"] > 70:
            bad.append("rr_range")
        if v["hr"] > 0 and v["pr"] > 0 and abs(v["hr"] - v["pr"]) > self.max_hr_pr_gap:
            bad.append("hr_pr_mismatch")
        if prev is not None:
            if prev["hr"] > 0 and v["hr"] > 0 and abs(v["hr"] - prev["hr"]) > self.max_dhr:
                bad.append("hr_jump")
            if prev["spo2"] > 0 and v["spo2"] > 0 and abs(v["spo2"] - prev["spo2"]) > self.max_dspo2:
                bad.append("spo2_jump")
            if prev["rr"] > 0 and v["rr"] > 0 and abs(v["rr"] - prev["rr"]) > self.max_drr:
                bad.append("rr_jump")
        return bad


# ----------------------------------------------------------------------------- trust
TRUST_PROBATION, TRUST_TRUSTED, TRUST_QUARANTINED, TRUST_REVOKED = "probation", "trusted", "quarantined", "revoked"


@dataclass
class TrustPolicy:
    init: float = 0.5
    good_step: float = 0.01
    trusted_at: float = 0.7
    quarantine_below: float = 0.2
    pen_tag: float = 0.30        # AEAD/tag failure
    pen_replay: float = 0.30     # replayed / stale sequence number
    pen_rate: float = 0.10       # token-bucket violation (per window)
    pen_plaus: float = 0.02      # plausibility violation (soft evidence)
    revoke_after_quarantines: int = 2


@dataclass
class TrustState:
    score: float
    state: str = TRUST_PROBATION
    quarantines: int = 0
    events: int = 0


class TrustManager:
    def __init__(self, pol: TrustPolicy | None = None):
        self.pol = pol or TrustPolicy()
        self.t: dict[bytes, TrustState] = {}

    def get(self, pid: bytes) -> TrustState:
        s = self.t.get(pid)
        if s is None:
            s = self.t[pid] = TrustState(self.pol.init)
        return s

    def good(self, pid: bytes) -> str:
        s = self.get(pid)
        if s.state in (TRUST_PROBATION, TRUST_TRUSTED):
            s.score = min(1.0, s.score + self.pol.good_step)
            if s.score >= self.pol.trusted_at:
                s.state = TRUST_TRUSTED
        return s.state

    def bad(self, pid: bytes, kind: str) -> str:
        s = self.get(pid)
        s.events += 1
        s.score -= {"tag": self.pol.pen_tag, "replay": self.pol.pen_replay,
                    "rate": self.pol.pen_rate, "plaus": self.pol.pen_plaus}[kind]
        if s.state in (TRUST_PROBATION, TRUST_TRUSTED) and s.score < self.pol.quarantine_below:
            s.state = TRUST_QUARANTINED
            s.quarantines += 1
        if s.quarantines >= self.pol.revoke_after_quarantines:
            s.state = TRUST_REVOKED
        return s.state

    def release(self, pid: bytes):
        s = self.get(pid)
        if s.state == TRUST_QUARANTINED:
            s.state, s.score = TRUST_PROBATION, self.pol.init


# ----------------------------------------------------------------------------- admission control
class TokenBucket:
    __slots__ = ("rate", "burst", "tokens", "t")

    def __init__(self, rate: float, burst: float, t0: float = 0.0):
        self.rate, self.burst, self.tokens, self.t = rate, burst, burst, t0

    def allow(self, now: float, cost: float = 1.0) -> bool:
        self.tokens = min(self.burst, self.tokens + (now - self.t) * self.rate)
        self.t = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False


@dataclass
class AdmissionPolicy:
    dev_rate: float = 8.0          # msgs/s per authenticated device (devices send 1-4 Hz)
    dev_burst: float = 16.0
    unauth_rate: float = 0.5       # admission attempts/s per unknown source
    unauth_burst: float = 3.0
    block_after: int = 20          # dropped (over-rate) frames from one source before an ACL block
    window: float = 2.0            # s, sliding window for counting drops
    # ---- guard v2: evidence-based blocking (an authentication failure is proof, not a rate symptom)
    v2: bool = True
    fail_k: int = 3                # authentication failures from a source not bound to any session
    fail_window: float = 30.0      # s
    block_s: float = 30.0          # first block is temporary ...
    backoff: float = 4.0           # ... and grows x4 at every repeat offence
    permanent_after: int = 3       # the 3rd block is permanent (until the operator releases it)
    ward_unauth_rate: float = 50.0     # aggregate budget for data frames without a session, per ward (frames/s)
    ward_unauth_burst: float = 100.0
    # ---- two-level rate control for an admitted session
    ingress_rate: float = 256.0    # pre-authentication bucket of the bound ingress (frames/s); it only protects the CPU
    ingress_burst: float = 512.0   # (a rejected frame costs ~10 us) and its overflow is dropped without any penalty
    session_rate: float = 8.0      # post-authentication bucket of the session: only frames that verify under the
    session_burst: float = 16.0    # session key count, so only the key holder can exceed it
    chan_alarm_k: int = 3          # failures on the bound ingress within chan_window -> channel alarm
    chan_window: float = 30.0


INF = float("inf")


class SourceGuard:
    """Pre-crypto ingress filter at the edge fog (per source MAC/pseudonym).

    v1: a source is blocked after `block_after` dropped frames within `window` seconds.
    v2 (default): in addition, a source that is not bound to an admitted session is blocked after
    `fail_k` authentication failures within `fail_window` (failed admission HMAC, frame without a
    session, wrong tag, replay). A legitimate device produces at most one such failure (a frame sent
    before it learns that its session is gone) and the counter is cleared by a successful admission,
    so honest devices are never blocked. Blocks are temporary with exponential back-off, and the
    unauthenticated traffic of the whole ward is capped by a shared budget, so many slow sources
    (each below every per-source threshold) cannot exhaust the edge CPU either."""

    def __init__(self, pol: AdmissionPolicy | None = None):
        self.pol = pol or AdmissionPolicy()
        self.buckets: dict = {}
        self.drops: dict = {}
        self.fails: dict = {}
        self.blocked: dict = {}      # src -> time of the first block (kept for reporting)
        self.until: dict = {}        # src -> end of the current block
        self.offences: dict = {}
        self.ward = TokenBucket(self.pol.ward_unauth_rate, self.pol.ward_unauth_burst, 0.0)
        self.ward_drops = 0
        self._last_sweep = None
        self.swept = 0
        self.evicted = 0
        self.peak = 0

    SWEEP_S = 5.0
    MAX_SOURCES = 262_144   # hard cap on tracked unbound sources per edge (memory budget under identity floods)

    def sweep(self, now: float):
        """Forget sources whose state is equivalent to a fresh entry: a full bucket, no drop or failure
        inside its counting window, and no active block. Decision-neutral (the next frame of a forgotten
        source sees exactly the state it would have seen), and it bounds the guard state by the number of
        sources active within the last max(window, fail_window) seconds."""
        if self._last_sweep is None:
            self._last_sweep = now
            return
        if now - self._last_sweep < self.SWEEP_S:
            return
        self._sweep_now(now)

    def _sweep_now(self, now: float):
        self._last_sweep = now
        p = self.pol
        for store, win in ((self.drops, p.window), (self.fails, p.fail_window)):
            for src in [s for s, dq in store.items() if not dq or now - dq[-1] > win]:
                del store[src]
        for src in [s for s, b in self.buckets.items()
                    if b.tokens + (now - b.t) * b.rate >= b.burst and s not in self.drops and s not in self.fails
                    and not self.is_blocked(s, now)]:
            del self.buckets[src]
            self.swept += 1

    def _evict(self, now: float):
        """Called only when MAX_SOURCES is reached. After a forced sweep, the oldest tracked sources that are
        not blocked are forgotten until 90% of the cap is free again. Blocked sources and their back-off history
        are always kept. A forgotten source restarts with a fresh bucket and no failure history; this bounds
        memory under an identity-rotating flood, where each source fails at most once anyway."""
        import os
        if os.environ.get("HSFA_GUARD_STRICT"):
            raise RuntimeError("guard source cap reached")
        self._sweep_now(now)
        target = int(self.MAX_SOURCES * 0.9)
        if len(self.buckets) <= target:
            return
        for src in list(self.buckets):
            if len(self.buckets) <= target:
                break
            if self.is_blocked(src, now) or src in self.offences:
                continue
            del self.buckets[src]
            self.drops.pop(src, None)
            self.fails.pop(src, None)
            self.evicted += 1

    def is_blocked(self, src, now: float) -> bool:
        u = self.until.get(src)
        return u is not None and now < u

    def _block(self, src, now: float):
        if self.is_blocked(src, now):
            return
        p = self.pol
        n = self.offences.get(src, 0) + 1
        self.offences[src] = n
        dur = INF if (not p.v2 or n >= p.permanent_after) else p.block_s * p.backoff ** (n - 1)
        self.until[src] = now + dur
        self.blocked.setdefault(src, now)
        self.fails.pop(src, None)
        self.drops.pop(src, None)

    @staticmethod
    def _count(store: dict, src, now: float, window: float) -> int:
        dq = store.get(src)          # a short list: it never holds more than the block threshold
        if dq is None:
            dq = store[src] = []
        dq.append(now)
        while dq and now - dq[0] > window:
            dq.pop(0)
        return len(dq)

    def admit(self, src, now: float, authenticated: bool, kind: str = "adm") -> bool:
        self.sweep(now)
        if self.is_blocked(src, now):
            return False
        p = self.pol
        if p.v2 and not authenticated and kind == "data" and not self.ward.allow(now):
            # ward budget for data frames from sources without a session: dropped before any crypto and
            # counted as a failure (a protocol violation). Admission requests are not budgeted: their
            # rejection costs one HMAC, and honest devices must be able to re-admit after an edge restart.
            self.ward_drops += 1
            self.note_failure(src, now)
            return False
        b = self.buckets.get(src)
        if b is None:
            if len(self.buckets) >= self.MAX_SOURCES:
                self._evict(now)
            b = self.buckets[src] = (TokenBucket(p.dev_rate, p.dev_burst, now) if authenticated
                                     else TokenBucket(p.unauth_rate, p.unauth_burst, now))
        if b.allow(now):
            return True
        if self._count(self.drops, src, now, p.window) >= p.block_after:
            self._block(src, now)
        return False

    def note_failure(self, src, now: float):
        """Authentication failure (bad HMAC/tag, replay, frame without session) from an unbound source."""
        p = self.pol
        if self._count(self.drops, src, now, p.window) >= p.block_after:
            self._block(src, now)
        if p.v2 and self._count(self.fails, src, now, p.fail_window) >= p.fail_k:
            self._block(src, now)

    def clear(self, src):
        """Successful admission from `src`: its failure evidence is discarded."""
        self.fails.pop(src, None)
        self.drops.pop(src, None)

    def release(self, src):
        """Operator release (or expiry handled by is_blocked)."""
        self.until.pop(src, None)
