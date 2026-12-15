# HSFA-ES: A Hierarchical and Secure Fog Architecture for Scalable IoT-Enabled Healthcare System

Code, formal models and raw results for the paper *HSFA-ES: A Hierarchical and Secure Fog Architecture for Scalable IoT-Enabled Healthcare System* (submitted to *High-Confidence Computing*, Elsevier).

Every number, table and figure in the paper is produced by **one notebook**, `HSFA_ES_pipeline.ipynb`, from four public datasets.

## Repository layout

| Path | Content |
|---|---|
| `HSFA_ES_pipeline.ipynb` | The complete pipeline: installs dependencies, writes the implementation, downloads and verifies the datasets, runs every experiment and ProVerif, and builds the tables |
| `hsfa/crypto.py` | Real primitives: DHKEM(X25519), Ed25519, AES-256-GCM, HKDF, HMAC; RSA-2048 and ECDSA for the compared schemes |
| `hsfa/core.py` | HSFA-ES entities: device, edge fog (T1), aggregation fog (T2), core fog (T3); admission, epoch keys with self-healing, signed alerts, revocation, device attestation |
| `hsfa/logic.py` | NEWS2-4 escalation, plausibility checks, trust manager, source-attributed guard |
| `hsfa/datasets.py`, `hsfa/dataprep.py` | Loaders and preparation of the four datasets |
| `hsfa/calibrate.py` | Per-operation cost measurement of every real code path |
| `hsfa/attacks.py` | Attack harness on the real implementation |
| `hsfa/prototype.py` | Networked prototype (separate processes over TCP, real cryptography) |
| `hsfa/sim.py` | Calibrated simulator (HSFA-ES, Ghani'25, Kaur'25, Islam'25, Cloud-only, Flat fog, Two-tier) |
| `hsfa/experiments.py` | All experiments (30 seeds; 10 for campus scale and saturation) |
| `scripts/summarize.py` | Builds the result tables and headline numbers from `results/` |
| `proverif/*.pv` | The four ProVerif models |
| `results/` | Raw outputs of the run reported in the paper (JSON), dataset verification report and ProVerif output |
| `figures/` | `make_figs.py` and the result figures of the paper |
| `results/tails_full*.json` | Full escalation-latency distribution, where the slowest alarms wait, and the staggered-batch cause test (Table 2 of the paper) |
| `results/capacity_measured.json` | Edge capacity of the real code measured on two cores, with the simulator at host-class costs (Section 7.3) |
| `results/capacity_all.json` | Edge capacity of HSFA-ES and the three recent schemes on real code paths, measured in one session (Table 3) |
| `results/faults_local.json`, `results/faults_local_summary.json` | Ablation and faults with local alarms (Table 6, Section 7.6) |
| `results/stats_local.json` | Mann–Whitney/Holm tests for local alarms (Appendix A) |
| `results/adm_flood.json` | Admission-flood cost at the edge (Section 7.4) |
| `results/ap_roam.json` | Compromised access point (11 behaviours), attestation during roaming and fail-over (Section 7.4) |
| `results/device_integrity.json` | Faulty sensors and compromised devices (Section 7.4) |
| `results/security_cost.json` | Cost of the security machinery against a bare decrypt-and-decide path, measured (Section 7.3) |
| `results/t3_attest.json` | T3 attestation verification and audit at 10,000-100,000 devices, measured (Section 7.7) |
| `results/alert_placement*.json` | Every scheme with local alarms; HSFA-ES at T2 and T3 (Table 3, Section 7.2) |
| `results/clinical_matched.json` | NEWS2-4 at the alarm burden of Islam'25 and onset PPV (Section 7.7) |
| `results/stats_supplementary.*` | All 48 statistical tests: n, means with 95% CIs, Hodges–Lehmann differences, Cliff's δ, unadjusted and Holm-adjusted p-values (Table A.1 of the paper) |

## Datasets (public, downloaded by the notebook)

* **WUSTL-EHMS-2020**: A. A. Hady et al., IEEE Access 8 (2020) 106576–106584.
* **ECU-IoHT**: M. Ahmed et al., Ad Hoc Networks 122 (2021) 102621.
* **MIT-BIH Arrhythmia Database** (all 48 records): PhysioNet.
* **PhysioNet/CinC Challenge 2019** (sepsis, 40,336 ICU stays): PhysioNet.

Datasets are not redistributed here. The notebook downloads them (a Kaggle API token `kaggle.json` is needed for the Kaggle mirrors) and checks every file against its published counts or digests (`results/dataset_report.json`, `results/dataset_files.csv`).

## How to reproduce

1. Open `HSFA_ES_pipeline.ipynb` in Google Colab or Kaggle.
2. In the first cell choose `MODE = "FULL"` (paper, 30 seeds) or `MODE = "QUICK"` (5 seeds).
3. Run all cells. Finished steps are cached, so an interrupted run resumes.
4. The last cell saves a zip with `results/`, the tables and the code that produced them.

To redraw the figures from the released results:

```bash
pip install -r requirements.txt
python figures/make_figs.py results figures
```

To check the formal models with ProVerif:

```bash
for f in proverif/*.pv; do proverif "$f"; done
```

## Citation

If you use this code, please cite the paper (citation will be added after publication).

## Licence

MIT, see `LICENSE`.
