"""Dataset acquisition and completeness verification for HSFA-ES.

Every dataset is obtained from a real source (Kaggle via the official `kaggle` CLI; for
MIT-BIH the official PhysioNet mirror is used only if no complete Kaggle copy is found),
then verified against the published dataset facts. If any check fails the pipeline stops:
no value is ever substituted or assumed.

Canonical layout written to DATA_DIR:
  wustl_ehms_2020.csv            (16,318 rows, with 'Attack Category')
  ecu_ioht.csv                   (111,207 rows, with 'Type of attack')
  mitbih/<rec>_sig.npy           (int16, shape (650000, 2), raw ADC units)
  mitbih/<rec>_beats.npy         (int64 sample indices of beat annotations)
  dataset_report.json            (sources, files, sizes, SHA-256, check results)
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import zipfile

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- published facts
WUSTL_FACTS = {"rows": 16318, "Attack Category": {"normal": 14272, "Spoofing": 1124, "Data Alteration": 922}}
ECU_FACTS = {"rows": 111207, "Type of attack": {"Smurf Attack": 77920, "No Attack": 23453, "Nmap Port Scan": 6836,
                                                "ARP Spoofing": 2359, "DoS Attack": 639}}
MITBIH_RECORDS = ["100", "101", "102", "103", "104", "105", "106", "107", "108", "109", "111", "112", "113", "114",
                  "115", "116", "117", "118", "119", "121", "122", "123", "124", "200", "201", "202", "203", "205",
                  "207", "208", "209", "210", "212", "213", "214", "215", "217", "219", "220", "221", "222", "223",
                  "228", "230", "231", "232", "233", "234"]
MITBIH_SAMPLES = 650000
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")

WUSTL_BIO = ["Temp", "SpO2", "Pulse_Rate", "SYS", "DIA", "Heart_rate", "Resp_Rate", "ST"]

# PhysioNet/CinC Challenge 2019 (early prediction of sepsis), public training sets A and B:
# 40,336 ICU stays from two hospital systems, hourly vitals and labs, Sepsis-3 labels; 2,932 septic stays.
SEPSIS_FACTS = {"patients": 40336, "septic": 2932, "set_A": 20336, "set_B": 20000}
SEPSIS_COLS = ["HR", "O2Sat", "Temp", "SBP", "Resp", "ICULOS", "SepsisLabel"]
SEPSIS_OPT = ["Age", "Gender"]          # demographics known at the bedside; used by the learned score if present
SEPSIS_S3 = "https://physionet-open.s3.amazonaws.com"
SEPSIS_PREFIX = "challenge-2019/1.0.0/training/training_set{}/"

KAGGLE_CANDIDATES = {
    "wustl": ["zeynepdemirta/wustl-ehsm-2020"],
    "ecu": [],
    "mitbih": ["mondejar/mitbih-database", "taejoongyoon/mitbit-arrhythmia-database"],
    "sepsis": ["salikhussaini49/prediction-of-sepsis"],
}
KAGGLE_SEARCH = {
    "wustl": ["wustl ehms", "WUSTL-EHMS-2020", "wustl ehms 2020 iomt"],
    "ecu": ["ECU_IoHT", "ECU-IoHT", "ECU IoHT", "IoT Healthcare Security Dataset", "internet of health things cyberattack"],
    "mitbih": ["mit-bih arrhythmia database", "mitbih database"],
    "sepsis": ["physionet sepsis 2019", "prediction of sepsis", "sepsis challenge 2019", "early prediction of sepsis"],
}
# Official sources (used only when no complete Kaggle copy is found; same verification applies)
OFFICIAL = {
    "wustl": [("url", "https://www.cse.wustl.edu/~jain/ehms/ftp/wustl-ehms-2020_with_attacks_categories.csv")],
    "ecu": [("url", "https://github.com/CSCRC-SCREED/ECU-IoHT/raw/main/dataset/ECU-IoHT-Dataset.xlsx"),
            ("git", "https://github.com/CSCRC-SCREED/ECU-IoHT.git")],
}
# SHA-256 of the official files (informative: a re-saved Kaggle copy may differ byte-wise but must pass all checks)
OFFICIAL_SHA256 = {
    "wustl-ehms-2020_with_attacks_categories.csv": "8359da96154fa60247df9d75e52d232077acb9886c09c36de2a0aaaee6cf2c25",
    "ECU-IoHT-Dataset.xlsx": "3d4c8d3f74f538e213219e50c6f8e3d95ef8ee22366ac625853976d5fd4fb527",
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def log(*a):
    print("[data]", *a, flush=True)


# --------------------------------------------------------------------------- kaggle helpers
def kaggle_ok() -> bool:
    try:
        r = subprocess.run(["kaggle", "--version"], capture_output=True, text=True, timeout=60)
        return r.returncode == 0
    except Exception:
        return False


def kaggle_search(q: str, max_mb: float = 2000) -> list[str]:
    r = subprocess.run(["kaggle", "datasets", "list", "-s", q, "--csv", "--max-size", str(int(max_mb * 1e6))],
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        r = subprocess.run(["kaggle", "datasets", "list", "-s", q, "--csv"], capture_output=True, text=True, timeout=120)
    refs = []
    for line in r.stdout.splitlines()[1:]:
        ref = line.split(",")[0].strip()
        if re.fullmatch(r"[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+", ref):   # ignore warnings / help text
            refs.append(ref)
    return refs[:6]


def kaggle_download(ref: str, dest: str) -> bool:
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+", ref):
        return False
    os.makedirs(dest, exist_ok=True)
    r = subprocess.run(["kaggle", "datasets", "download", "-d", ref, "-p", dest, "--unzip"],
                       capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:   # newer CLI versions take the reference positionally
        r = subprocess.run(["kaggle", "datasets", "download", ref, "-p", dest, "--unzip"],
                           capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        log("download failed", ref, r.stderr.strip()[-300:])
        return False
    for z in glob.glob(os.path.join(dest, "**", "*.zip"), recursive=True):
        try:
            with zipfile.ZipFile(z) as zz:
                zz.extractall(os.path.dirname(z))
        except Exception:
            pass
    return True


def official_download(key: str, dest: str) -> bool:
    os.makedirs(dest, exist_ok=True)
    for kind, src in OFFICIAL.get(key, []):
        try:
            if kind == "url":
                import urllib.request
                fn = os.path.join(dest, os.path.basename(src))
                urllib.request.urlretrieve(src, fn)
                if os.path.getsize(fn) > 1000:
                    return True
            elif kind == "git":
                r = subprocess.run(["git", "clone", "-q", "--depth", "1", src, os.path.join(dest, "repo")],
                                   capture_output=True, text=True, timeout=600)
                if r.returncode == 0:
                    return True
        except Exception as e:
            log("official download failed", src, e)
    return False


def all_files(root: str) -> list[str]:
    return [p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True) if os.path.isfile(p)]


# --------------------------------------------------------------------------- readers / validators
CANON = {c: c for c in WUSTL_BIO + ["SrcBytes", "Attack Category", "Time", "Source", "Length", "Type of attack"]}


def _key(c: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


ALIASES = {_key(c): c for c in CANON}
ALIASES.update({_key("attack_cat"): "Attack Category", _key("AttackCategory"): "Attack Category",
                _key("attack_type"): "Type of attack", _key("TypeOfAttack"): "Type of attack"})


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map spelling variants of the required column names (case, spaces, underscores) to canonical names."""
    ren = {}
    for c in df.columns:
        k = _key(c)
        if k in ALIASES and ALIASES[k] not in df.columns and ALIASES[k] not in ren.values():
            ren[c] = ALIASES[k]
    df = df.rename(columns=ren)
    for c in ("Attack Category", "Type of attack"):
        if c in df.columns and df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip()
    return df


def read_table(path: str) -> pd.DataFrame | None:
    try:
        if path.lower().endswith(".csv"):
            return normalise_columns(pd.read_csv(path, low_memory=False))
        if path.lower().endswith((".xlsx", ".xls")):
            return normalise_columns(pd.read_excel(path))
    except Exception as e:
        log("cannot read", path, e)
    return None


def check_wustl(df: pd.DataFrame) -> tuple[bool, dict]:
    res = {"rows": len(df), "rows_ok": len(df) == WUSTL_FACTS["rows"]}
    miss = [c for c in WUSTL_BIO + ["SrcBytes", "Attack Category"] if c not in df.columns]
    res["missing_columns"] = miss
    if not miss:
        vc = df["Attack Category"].value_counts().to_dict()
        res["label_counts"] = {k: int(v) for k, v in vc.items()}
        res["labels_ok"] = all(vc.get(k, -1) == v for k, v in WUSTL_FACTS["Attack Category"].items())
        res["null_cells_in_used_columns"] = int(df[WUSTL_BIO + ["SrcBytes"]].isna().sum().sum())
    res["columns"] = int(df.shape[1])
    res["null_cells_total"] = int(df.isna().sum().sum())
    res["duplicate_rows"] = int(df.duplicated().sum())
    ok = (res["rows_ok"] and not miss and res.get("labels_ok", False) and res.get("null_cells_in_used_columns", 1) == 0
          and res["null_cells_total"] == 0 and res["duplicate_rows"] == 0 and res["columns"] >= 44)
    return ok, res


def check_ecu(df: pd.DataFrame) -> tuple[bool, dict]:
    res = {"rows": len(df), "rows_ok": len(df) == ECU_FACTS["rows"]}
    need = ["Time", "Source", "Length", "Type of attack"]
    miss = [c for c in need if c not in df.columns]
    res["missing_columns"] = miss
    if not miss:
        vc = df["Type of attack"].value_counts().to_dict()
        res["label_counts"] = {k: int(v) for k, v in vc.items()}
        res["labels_ok"] = all(vc.get(k, -1) == v for k, v in ECU_FACTS["Type of attack"].items())
        res["null_cells_in_used_columns"] = int(df[need].isna().sum().sum())
    res["duplicate_rows"] = int(df.duplicated().sum())
    seq_ok = True
    if "No." in df.columns:           # Wireshark packet numbers must run 1..N without gaps
        no = pd.to_numeric(df["No."], errors="coerce")
        seq_ok = bool(no.notna().all() and no.min() == 1 and no.max() == len(df) and no.is_unique)
        res["packet_numbers_contiguous"] = seq_ok
    ok = (res["rows_ok"] and not miss and res.get("labels_ok", False) and res.get("null_cells_in_used_columns", 1) == 0
          and res["duplicate_rows"] == 0 and seq_ok)
    return ok, res


def find_table(root: str, checker) -> tuple[str | None, pd.DataFrame | None, dict]:
    best = (None, None, {"error": "no table found"})
    for p in sorted(all_files(root), key=lambda x: -os.path.getsize(x)):
        if not p.lower().endswith((".csv", ".xlsx", ".xls")):
            continue
        df = read_table(p)
        if df is None:
            continue
        ok, info = checker(df)
        info["file"] = os.path.relpath(p, root)
        if ok:
            return p, df, info
        best = (None, None, info)
    return best


# --------------------------------------------------------------------------- MIT-BIH formats
def _read_212(dat: str, n: int = MITBIH_SAMPLES) -> np.ndarray:
    raw = np.fromfile(dat, dtype=np.uint8)
    b = raw[: (len(raw) // 3) * 3].reshape(-1, 3).astype(np.int32)
    s1 = b[:, 0] | ((b[:, 1] & 0x0F) << 8)
    s2 = b[:, 2] | ((b[:, 1] & 0xF0) << 4)
    s1 = np.where(s1 > 2047, s1 - 4096, s1)
    s2 = np.where(s2 > 2047, s2 - 4096, s2)
    return (np.stack([s1, s2], 1)[:n] - 1024).astype(np.int16)  # ADC zero = 1024 (header)


def _read_atr(atr: str) -> np.ndarray:
    """Beat annotation sample indices from a WFDB .atr file (MIT format)."""
    try:
        import wfdb
        a = wfdb.rdann(atr[:-4], "atr")
        return np.array([s for s, sym in zip(a.sample, a.symbol) if sym in BEAT_SYMBOLS], dtype=np.int64)
    except Exception:
        return np.array([], dtype=np.int64)


def mitbih_from_wfdb(root: str, out: str) -> dict:
    found = {}
    files = all_files(root)
    for rec in MITBIH_RECORDS:
        dat = [p for p in files if os.path.basename(p) == f"{rec}.dat"]
        atr = [p for p in files if os.path.basename(p) == f"{rec}.atr"]
        hea = [p for p in files if os.path.basename(p) == f"{rec}.hea"]
        if dat and atr and hea:
            head = open(hea[0]).readline().split()
            if len(head) >= 4 and head[3].isdigit() and int(head[3]) != MITBIH_SAMPLES:
                continue                      # not the full 30-min record
            sig = _read_212(dat[0])
            beats = _read_atr(atr[0])
            np.save(os.path.join(out, f"{rec}_sig.npy"), sig)
            np.save(os.path.join(out, f"{rec}_beats.npy"), beats)
            found[rec] = {"files": [os.path.relpath(x, root) for x in (dat[0], hea[0], atr[0])],
                          "sha256": {os.path.basename(x): sha256(x) for x in (dat[0], hea[0], atr[0])}}
    return found


def mitbih_from_csv(root: str, out: str) -> dict:
    """Kaggle CSV export: <rec>.csv with 'sample #', 'MLII', <lead2> and <rec>annotations.txt."""
    found = {}
    files = all_files(root)
    for rec in MITBIH_RECORDS:
        csv = [p for p in files if os.path.basename(p) == f"{rec}.csv"]
        ann = [p for p in files if re.fullmatch(rf"{rec}annotations?\.txt", os.path.basename(p))]
        if not (csv and ann):
            continue
        df = pd.read_csv(csv[0])
        cols = [c for c in df.columns if "sample" not in c.lower()]
        if len(cols) < 2:
            continue
        sig = df[cols[:2]].to_numpy().astype(np.int32)
        sig = (sig - 1024).astype(np.int16) if sig.min() >= 0 else sig.astype(np.int16)
        beats = []
        for line in open(ann[0], errors="ignore").read().splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 3 and parts[2] in BEAT_SYMBOLS:
                try:
                    beats.append(int(parts[1]))
                except ValueError:
                    pass
        np.save(os.path.join(out, f"{rec}_sig.npy"), sig[:MITBIH_SAMPLES])
        np.save(os.path.join(out, f"{rec}_beats.npy"), np.array(beats, dtype=np.int64))
        found[rec] = {"files": [os.path.relpath(x, root) for x in (csv[0], ann[0])],
                      "sha256": {os.path.basename(x): sha256(x) for x in (csv[0], ann[0])}}
    return found


def check_mitbih(out: str) -> tuple[bool, dict]:
    res = {"expected_records": len(MITBIH_RECORDS), "missing": [], "short": [], "no_beats": []}
    for rec in MITBIH_RECORDS:
        s, b = os.path.join(out, f"{rec}_sig.npy"), os.path.join(out, f"{rec}_beats.npy")
        if not (os.path.exists(s) and os.path.exists(b)):
            res["missing"].append(rec)
            continue
        sig = np.load(s, mmap_mode="r")
        if sig.shape[0] != MITBIH_SAMPLES or sig.shape[1] != 2:
            res["short"].append(rec)
        beats = np.load(b)
        if len(beats) < 1000 or beats.max() >= MITBIH_SAMPLES or beats.min() < 0:
            res["no_beats"].append(rec)
        res.setdefault("beats_per_record", {})[rec] = int(len(beats))
    res["records_complete"] = len(MITBIH_RECORDS) - len(res["missing"]) - len(set(res["short"]) | set(res["no_beats"]))
    res["total_beats"] = int(sum(res.get("beats_per_record", {}).values()))
    return res["records_complete"] == len(MITBIH_RECORDS), res


# --------------------------------------------------------------------------- orchestration
def acquire(data_dir: str, manual_dirs: list[str] = (), use_kaggle: bool = True, allow_physionet: bool = True,
            strict: bool = True, allow_official: bool = True) -> dict:
    os.makedirs(data_dir, exist_ok=True)
    raw = os.path.join(data_dir, "_raw")
    os.makedirs(raw, exist_ok=True)
    report = {}
    have_kaggle = use_kaggle and kaggle_ok()
    log("kaggle CLI available:", have_kaggle)

    def sources(key):
        for d in manual_dirs:
            if d and os.path.isdir(d):
                yield f"local:{d}", d
        if have_kaggle:
            tried = set()
            refs = list(KAGGLE_CANDIDATES[key])
            for q in KAGGLE_SEARCH[key]:
                try:
                    refs += kaggle_search(q)
                except Exception as e:
                    log("search failed", q, e)
            for ref in refs:
                if ref in tried:
                    continue
                tried.add(ref)
                dest = os.path.join(raw, key, ref.replace("/", "__"))
                if not os.path.isdir(dest) or not all_files(dest):
                    log("downloading", key, "from kaggle:", ref)
                    if not kaggle_download(ref, dest):
                        continue
                yield f"kaggle:{ref}", dest
        if allow_official and key in OFFICIAL:
            dest = os.path.join(raw, key, "official")
            if (os.path.isdir(dest) and all_files(dest)) or official_download(key, dest):
                yield f"official:{OFFICIAL[key][0][1]}", dest

    # ---- tables
    for key, checker, fname in [("wustl", check_wustl, "wustl_ehms_2020.csv"), ("ecu", check_ecu, "ecu_ioht.csv")]:
        report[key] = {"ok": False, "tried": []}
        for src, root in sources(key):
            p, df, info = find_table(root, checker)
            report[key]["tried"].append({"source": src, **info})
            if p is not None:
                dst = os.path.join(data_dir, fname)
                df.to_csv(dst, index=False)
                h = sha256(p)
                report[key].update(ok=True, source=src, file=os.path.relpath(p, root), size_bytes=os.path.getsize(p),
                                   sha256=h, checks=info,
                                   identical_to_official_file=h in OFFICIAL_SHA256.values())
                log(f"{key}: OK from {src} ({info['file']})")
                break
        if not report[key]["ok"]:
            log(f"{key}: NOT FOUND COMPLETE in any source")

    # ---- MIT-BIH
    mo = os.path.join(data_dir, "mitbih")
    os.makedirs(mo, exist_ok=True)
    report["mitbih"] = {"ok": False, "tried": []}
    for src, root in sources("mitbih"):
        shutil.rmtree(mo, ignore_errors=True); os.makedirs(mo, exist_ok=True)   # one complete source, no mixing
        f = mitbih_from_wfdb(root, mo)
        f.update({k: v for k, v in mitbih_from_csv(root, mo).items() if k not in f})
        ok, info = check_mitbih(mo)
        report["mitbih"]["tried"].append({"source": src, "records_found_here": len(f), **info})
        if ok:
            report["mitbih"].update(ok=True, source=src, checks=info, files=f)
            log(f"mitbih: OK, all 48 records from {src}")
            break
    if not report["mitbih"]["ok"] and allow_physionet:
        try:
            import wfdb
            dl = os.path.join(raw, "mitbih", "physionet")
            shutil.rmtree(mo, ignore_errors=True); os.makedirs(mo, exist_ok=True)
            os.makedirs(dl, exist_ok=True)
            log("mitbih: official PhysioNet copy (mitdb 1.0.0)")
            have = [r for r in MITBIH_RECORDS if all(os.path.exists(os.path.join(dl, f"{r}.{e}")) for e in ("dat", "hea", "atr"))]
            if len(have) < len(MITBIH_RECORDS):     # files kept from an earlier run are re-verified, not re-downloaded
                wfdb.dl_database("mitdb", dl, records=MITBIH_RECORDS, annotators=["atr"])
            f = mitbih_from_wfdb(dl, mo)
            ok, info = check_mitbih(mo)
            report["mitbih"]["tried"].append({"source": "physionet:mitdb/1.0.0", **info})
            if ok:
                report["mitbih"].update(ok=True, source="physionet:mitdb/1.0.0", checks=info, files=f)
                log("mitbih: OK, all 48 records from PhysioNet")
        except Exception as e:
            log("physionet download failed:", e)

    # ---- PhysioNet 2019 sepsis (outcome-labelled clinical validation)
    report["sepsis"] = {"ok": False, "tried": []}
    import itertools
    off = [("official:physionet-open/challenge-2019", os.path.join(raw, "sepsis", "official"))] if allow_physionet else []
    for src, root in itertools.chain(sources("sepsis"), off):     # lazy: stops at the first complete copy
        if src.startswith("official:"):
            try:
                if not official_download_sepsis(root):
                    continue
            except Exception as e:
                log("sepsis: official download failed:", e)
                continue
        fdesc, df, info = find_sepsis(root)
        report["sepsis"]["tried"].append({"source": src, **info})
        if df is not None:
            write_sepsis(df, data_dir)
            report["sepsis"].update(ok=True, source=src, file=fdesc, checks=info)
            log(f"sepsis: OK from {src} ({info['patients']} patients, {info['septic']} septic, {info['rows']} hourly rows)")
            break
    if not report["sepsis"]["ok"]:
        log("sepsis: NOT FOUND COMPLETE in any source")

    json.dump(report, open(os.path.join(data_dir, "dataset_report.json"), "w"), indent=1, default=str)
    missing = [k for k in ("wustl", "ecu", "mitbih", "sepsis") if not report[k]["ok"]]
    if missing and strict:
        raise RuntimeError(f"Incomplete datasets: {missing}. Nothing will be computed. See dataset_report.json; "
                           f"upload the official files to one of {list(manual_dirs)} and re-run.")
    return report


# --------------------------------------------------------------------------- PhysioNet 2019 sepsis
def _psv_tree(root: str) -> list[str]:
    return sorted(glob.glob(os.path.join(root, "**", "p*.psv"), recursive=True))


def _set_of(pid: int) -> int:
    return 1 if pid >= 100000 else 0          # set A: p000001-p020643, set B: p100001-p120000


def sepsis_from_psv(files: list[str]) -> pd.DataFrame:
    parts = []
    for f in files:
        d = pd.read_csv(f, sep="|", usecols=lambda c: c in SEPSIS_COLS + SEPSIS_OPT)
        d["Patient_ID"] = int(re.findall(r"p(\d+)\.psv$", f)[0])
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def official_download_sepsis(dest: str, threads: int = 48) -> bool:
    """Official copy from the PhysioNet open-data bucket (AWS Open Data): every training file of sets A
    and B is listed and downloaded, then packed into one table (one file to verify and to cache)."""
    import urllib.parse
    import urllib.request
    import xml.etree.ElementTree as ET
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(dest, exist_ok=True)
    out = os.path.join(dest, "sepsis_combined.csv.gz")
    if os.path.exists(out):
        return True
    ns = "{http://s3.amazonaws.com/doc/2006-03-01/}"
    keys = []
    for st in ("A", "B"):
        tok = None
        while True:
            q = {"list-type": "2", "prefix": SEPSIS_PREFIX.format(st)}
            if tok:
                q["continuation-token"] = tok
            x = ET.fromstring(urllib.request.urlopen(SEPSIS_S3 + "/?" + urllib.parse.urlencode(q), timeout=60).read())
            keys += [k.text for k in x.iter(ns + "Key") if k.text.endswith(".psv")]
            tok = x.findtext(ns + "NextContinuationToken")
            if not tok:
                break
    log(f"sepsis: {len(keys)} files listed in the PhysioNet bucket; downloading")

    def get(k):
        for attempt in range(5):
            try:
                b = urllib.request.urlopen(SEPSIS_S3 + "/" + k, timeout=60).read()
                d = pd.read_csv(__import__("io").BytesIO(b), sep="|", usecols=lambda c: c in SEPSIS_COLS + SEPSIS_OPT)
                d["Patient_ID"] = int(re.findall(r"p(\d+)\.psv$", k)[0])
                return d
            except Exception:
                time.sleep(1 + attempt)
        return None
    with ThreadPoolExecutor(threads) as ex:
        parts = list(ex.map(get, keys))
    if any(p is None for p in parts):
        log("sepsis: some files could not be downloaded:", sum(p is None for p in parts))
        return False
    pd.concat(parts, ignore_index=True).to_csv(out, index=False, compression="gzip")
    return True


def check_sepsis(df: pd.DataFrame) -> tuple[bool, dict]:
    info = {}
    df = df.rename(columns={c: "Patient_ID" for c in df.columns if _key(c) in ("patientid", "patient", "pid")})
    miss = [c for c in SEPSIS_COLS + ["Patient_ID"] if c not in df.columns]
    if miss:
        return False, {"missing_columns": miss}
    pid = pd.to_numeric(df["Patient_ID"], errors="coerce")
    info["rows"] = int(len(df))
    info["patients"] = int(pid.nunique())
    sept = df.groupby(pid)["SepsisLabel"].max()
    info["septic"] = int((sept > 0).sum())
    info["label_nulls"] = int(df["SepsisLabel"].isna().sum())
    mono = df.assign(_p=pid).groupby("_p")["ICULOS"].apply(lambda s: bool(np.all(np.diff(s.to_numpy()) > 0)))
    info["iculos_strictly_increasing_all_patients"] = bool(mono.all())
    sets = pid.drop_duplicates().map(_set_of)
    info["set_A"], info["set_B"] = int((sets == 0).sum()), int((sets == 1).sum())
    ok = (info["patients"] == SEPSIS_FACTS["patients"] and info["septic"] == SEPSIS_FACTS["septic"]
          and info["label_nulls"] == 0 and info["iculos_strictly_increasing_all_patients"])
    info["sets_match_published"] = (info["set_A"], info["set_B"]) == (SEPSIS_FACTS["set_A"], SEPSIS_FACTS["set_B"])
    return ok, info


def find_sepsis(root: str):
    """Returns (description, DataFrame, info) for the first complete copy of the 2019 sepsis data in root."""
    comb = sorted(glob.glob(os.path.join(root, "**", "sepsis_combined.csv.gz"), recursive=True))
    tried = []
    for f in comb:
        df = pd.read_csv(f)
        ok, info = check_sepsis(df)
        tried.append({"file": os.path.relpath(f, root), **info})
        if ok:
            return os.path.relpath(f, root), df, {"file": os.path.relpath(f, root), **info}
    psv = _psv_tree(root)
    if len(psv) >= 1000:
        df = sepsis_from_psv(psv)
        ok, info = check_sepsis(df)
        tried.append({"file": f"{len(psv)} .psv files", **info})
        if ok:
            out = os.path.join(root, "sepsis_combined.csv.gz")
            df.to_csv(out, index=False, compression="gzip")
            return f"{len(psv)} .psv files", df, {"file": f"{len(psv)} .psv files", **info}
    for f in all_files(root):
        if not f.lower().endswith((".csv", ".csv.gz", ".parquet")) or os.path.getsize(f) < 20e6 or f in comb:
            continue
        try:
            df = pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f)
        except Exception:
            continue
        ok, info = check_sepsis(df)
        tried.append({"file": os.path.relpath(f, root), **info})
        if ok:
            df.to_csv(os.path.join(root, "sepsis_combined.csv.gz"), index=False, compression="gzip")   # one file to cache
            return os.path.relpath(f, root), df, {"file": os.path.relpath(f, root), **info}
    return None, None, {"tried_files": tried[-5:]}


def write_sepsis(df: pd.DataFrame, data_dir: str):
    df = df.rename(columns={c: "Patient_ID" for c in df.columns if _key(c) in ("patientid", "patient", "pid")})
    pid = pd.to_numeric(df["Patient_ID"]).to_numpy().astype(np.int32)
    o = np.lexsort((df["ICULOS"].to_numpy(), pid))
    np.savez_compressed(os.path.join(data_dir, "sepsis.npz"), pid=pid[o],
                        set=np.array([_set_of(int(x)) for x in pid[o]], np.int8),
                        **{c: df[c].to_numpy(dtype=float)[o] for c in SEPSIS_COLS + [c for c in SEPSIS_OPT if c in df.columns]})


def summary_table(report: dict) -> pd.DataFrame:
    rows = []
    w, e, m = report.get("wustl", {}), report.get("ecu", {}), report.get("mitbih", {})
    if w.get("ok"):
        c = w["checks"]
        rows.append(["WUSTL-EHMS-2020", w["source"], w["file"], c["rows"], WUSTL_FACTS["rows"], str(c["label_counts"]),
                     "PASS" + (" (byte-identical to official)" if w.get("identical_to_official_file") else "")])
    else:
        rows.append(["WUSTL-EHMS-2020", "-", "-", "-", WUSTL_FACTS["rows"], "-", "FAIL"])
    if e.get("ok"):
        c = e["checks"]
        rows.append(["ECU-IoHT", e["source"], e["file"], c["rows"], ECU_FACTS["rows"], str(c["label_counts"]),
                     "PASS" + (" (byte-identical to official)" if e.get("identical_to_official_file") else "")])
    else:
        rows.append(["ECU-IoHT", "-", "-", "-", ECU_FACTS["rows"], "-", "FAIL"])
    if m.get("ok"):
        c = m["checks"]
        rows.append(["MIT-BIH Arrhythmia", m["source"], f"{c['records_complete']} records x (signal+annotations)",
                     c["records_complete"], 48, "missing: none", "PASS"])
    else:
        rows.append(["MIT-BIH Arrhythmia", "-", "-", "-", 48, "-", "FAIL"])
    sp = report.get("sepsis", {})
    if sp.get("ok"):
        c = sp["checks"]
        rows.append(["PhysioNet 2019 sepsis", sp["source"], sp["file"], f"{c['patients']} stays ({c['rows']} h)",
                     SEPSIS_FACTS["patients"], f"septic {c['septic']} / {SEPSIS_FACTS['septic']}; A/B {c['set_A']}/{c['set_B']}", "PASS"])
    else:
        rows.append(["PhysioNet 2019 sepsis", "-", "-", "-", SEPSIS_FACTS["patients"], "-", "FAIL"])
    return pd.DataFrame(rows, columns=["Dataset", "Source", "File(s)", "Found", "Expected", "Label counts", "Status"])