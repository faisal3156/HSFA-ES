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
