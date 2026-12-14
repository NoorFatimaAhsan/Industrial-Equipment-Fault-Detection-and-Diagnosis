# Knowledge-Based System for Industrial Equipment Fault Diagnosis

![Python](https://img.shields.io/badge/python-tested%20on%203.12-blue) ![Tests](https://img.shields.io/badge/tests-31%20passing-brightgreen)

A **knowledge-based system (KBS)** that diagnoses faults in a CNC milling machine, recommends a maintenance action, explains how it reached its conclusion, answers plain-English questions about its knowledge, and **learns from technician feedback**.
Built for the *CT-359 Knowledge Based Systems* complex computing problem on the AI4I 2020 predictive-maintenance data.

![Web console](results/figures/fig_ui_console.png)

## The five components of a KBS

| Component | In this project | Where |
|---|---|---|
| **Knowledge base** | Ontology (114 triples), frames, 31 production rules with certainty factors, action table, stakeholder profiles | `knowledge_base/` |
| **Inference engine** | Forward + backward chaining, MYCIN certainty factors, conflict resolution, safety-constrained recommender | `kbs/engine.py`, `kbs/recommender.py` |
| **User interface** | Web console, plain-English question box, command-line chat and demo | `app.py`, `ui/`, `ask.py`, `demo.py`, `kbs/query.py` |
| **Explanation facility** | HOW (rules fired, CF arithmetic), WHY-NOT / WHAT-IF (refuted rules, missing evidence, best case) | `kbs/explain.py` |
| **Learning** | Offline certainty-factor calibration from records + online relearning from technician feedback | `step5_*.py`, `kbs/learning.py`, `learn.py` |

![Architecture](results/figures/fig_architecture.png)

## Quick start

```bash
git clone <your-repo-url> && cd <repo>
pip install -r requirements.txt

python run_all.py          # whole pipeline: impurities -> wrangling -> knowledge base -> calibration -> ML -> evaluation -> tests
python app.py              # web UI at http://127.0.0.1:5000
python ask.py              # ask questions in plain English (or: python ask.py "What causes HDF?")
python demo.py --all       # 7 command-line demo scenarios
python learn.py --status   # learning from technician feedback (--relearn / --reset)
```

Try in the UI: load a scenario, mark a sensor *unknown*, click a symptom, or type `Type L, air temperature 300, process temperature 308.2, rpm 1300, torque 46` into the question box.

## What it can do

- **Diagnose** from sensor readings and operator observations, including **missing** and **conflicting** evidence (a sensor that is offline is never guessed; a symptom can be contradicted by a sensor).
- **Recommend** a maintenance action ranked by stakeholder profile (safety-first, balanced, production-first, cost-first). A fault with severity >= 4/5 is **never deferred** by any profile.
- **Explain**: the full rule trace, the certainty-factor arithmetic, overridden rules, the evidence still needed and the best-case belief.
- **Answer questions**: causes, symptoms, actions, cost/downtime, thresholds, rules, stakeholders. Every answer lists its sources. (Keyword-based; no external AI or language model.)
- **Learn**: technicians confirm or correct a diagnosis; certainty factors are relearned into a separate file, so the original knowledge is never overwritten and learning can be reset.

![Learning from feedback](results/figures/fig_ui_learning.png)

## Data

The **original Kaggle AI4I 2020 dataset is clean** (no missing values, no duplicates). To exercise and demonstrate data wrangling, we **intentionally modified a copy to add impurities** (duplicates, conflicting keys, bad/missing product types, missing and non-numeric sensor values, impossible readings, missing labels; fixed seed), then cleaned it and verified the result against the untouched original. Operator observations do not exist in public data and are **simulated** (documented, seeded). See [`data/README.md`](data/README.md).

## Results (held-out test split, 2,000 records)

| Method | Macro-F1 on HDF / PWF / OSF |
|---|---|
| KBS (sensor rules) | 0.97 |
| KBS (+ operator evidence) | 0.93 |
| Random forest / decision tree (engineered features) | 0.97 / 0.96 |
| Random forest / decision tree (raw features) | 0.87 / 0.74 |

The rule base is **on par with, not better than**, machine learning on the sensor-explainable faults; the ML models only do well when given knowledge-derived features. **Tool-wear failure is not solved by any method** (best F1 0.24). The KBS's advantages are the full explanation, enforceable safety rules, use of non-sensor knowledge and learning from feedback. Full analysis in the report.

## Limitations (stated honestly)

- Failure labels follow the same thresholds the rules encode, so rule accuracy is an upper bound, not proof of generalisation to a real plant.
- Operator observations are simulated; cost, downtime and safety values are expert estimates; the injected impurities are synthetic.
- Learning adjusts certainty factors of existing rules only (no new rules); the demonstration uses simulated feedback.
- Question answering is keyword-based; unusual phrasings can be missed.
- The web UI is a local single-user prototype.

## Repository layout

```
app.py, ui/                 web UI (Flask + single-page front end)
ask.py, kbs/query.py        question answering        learn.py, kbs/learning.py   learning from feedback
demo.py                     command-line demo         run_all.py                  full pipeline
kbs/                        engine, recommender, explanation, features, config
knowledge_base/             ontology, frames, rules, actions, stakeholder profiles
step0 ... step9_*.py        pipeline steps (inject impurities, clean, build KB, enrich, calibrate, train, evaluate, ...)
tests/                      31 tests (engine 11, question answering 14, learning 6)
data/  results/             datasets, metrics, figures
report/  presentation/      project report (Word) and slides (PDF) + speaker notes
```

Run the tests: `python tests/test_kbs.py && python tests/test_query.py && python tests/test_learning.py`.
`report/build_report.py` regenerates the report from `results/`, but needs the course report template saved as `report/KBS_CCP_Report_Template.docx` (not included).

## Credits

Dataset: S. Matzka, *Explainable Artificial Intelligence for Predictive Maintenance Applications*, AI4I 2020 (UCI ML Repository, id 601).
Certainty factors: E. H. Shortliffe and B. G. Buchanan, *A model of inexact reasoning in medicine*, Math. Biosciences, 1975.
Team: [Team member names] · [University / course] · 2026.
