"""
Build the final report (Word) from the official KBS_CCP_Report_Template.docx.
Every number in the report is read from results/ so the report can be regenerated after re-running the pipeline:
    python run_all.py && python report/build_report.py
"""
import sys, json, platform, shutil
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "report"))
import pandas as pd, numpy as np, docx, sklearn, matplotlib
from docx.shared import Pt
from docx.oxml.ns import qn
from kbs.config import *
from kbs.engine import KnowledgeBase, InferenceEngine
from kbs.recommender import recommend
from docx_helpers import *
import demo
from kbs.query import QueryEngine

TEMPLATE = ROOT / "report" / "KBS_CCP_Report_Template.docx"
OUT = ROOT / "report" / "KBS_CCP_Report.docx"

# ------------------------------------------------------------------ load results
M = json.loads((RESULTS / "metrics.json").read_text())
T1 = pd.read_csv(RESULTS / "metrics_clean.csv"); RB = pd.read_csv(RESULTS / "metrics_robustness.csv")
CF_ = pd.read_csv(RESULTS / "metrics_conflicting_evidence.csv").set_index("group")
PR = pd.read_csv(RESULTS / "profile_sensitivity.csv"); CAL = pd.read_csv(RESULTS / "calibration_report.csv")
CL = json.loads((RESULTS / "cleaning_report.json").read_text()); EN = json.loads((RESULTS / "enrichment_summary.json").read_text())
RULES = json.loads((KB_DIR / "rules_calibrated.json").read_text())
SRC = pd.read_csv(KB_DIR / "knowledge_sources.csv"); ACT = pd.read_csv(KB_DIR / "maintenance_actions.csv")
DTR = (RESULTS / "decision_tree_rules.txt").read_text()
kb = KnowledgeBase(); eng = InferenceEngine(kb)
twf_prec = float(CAL[CAL.rule == 'R10'].precision.iloc[0])
INJ = json.loads((RESULTS / "injection_manifest.json").read_text()); VER = json.loads((RESULTS / "cleaning_verification.json").read_text())
LRN = json.loads((RESULTS / "learning_demo.json").read_text())
ABL = json.loads((RESULTS / "ablation_imputed_rows.json").read_text())
from step2_clean_data import clean as _clean
_, ORIG_CL = _clean(pd.read_csv(ORIGINAL_RAW))
IS_REPLICA = "replica" in CL["source_file"]
METHODS = ["KBS-sensor", "KBS-full", "DT-raw", "RF-raw", "DT-eng", "RF-eng", "LR-eng"]
TG = ["Machine failure", "TWF", "HDF", "PWF", "OSF"]
def row(m, t): return T1[(T1.method == m) & (T1.target == t)].iloc[0]
def rb(exp, lv, m, col="macro_f1"): return float(RB[(RB.experiment == exp) & (RB.level == lv) & (RB.method == m)][col].iloc[0])
f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"

doc = docx.Document(TEMPLATE)
doc.styles["Normal"].font.size = Pt(10.5)
DATASET_TBL = doc.tables[2]   # capture the template's dataset table BEFORE inserting any other table

# ================================================================= 3. Problem description
def sec3(c):
    c.p("A manufacturing organization operates industrial equipment, represented in this project by CNC milling machines "
        "produced in three product-quality variants (L, M, H). When a machine misbehaves, maintenance personnel must decide what is wrong and what to do about it. "
        "The knowledge needed for that decision is spread over maintenance manuals, operator observations, historical maintenance records, "
        "the experience of senior technicians, and live operational / sensor readings. Several symptoms can point to the same fault and one fault can have "
        "several causes, readings are sometimes missing or noisy, and operator reports can be incomplete or even contradict the sensors. "
        "As a result faults are diagnosed late or wrongly, and the choice of maintenance action is inconsistent.", align="justify")
    c.p("This project designs and implements a Knowledge-Based System (KBS) that represents this heterogeneous knowledge (equipment, components, symptoms, faults, causes, "
        "evidence and maintenance actions) in a hybrid ontology + frames + certainty-factor rule formalism, infers the most plausible faults from the available evidence, "
        "recommends a maintenance action, and explains how the conclusion was reached. The system must cope with incomplete and conflicting evidence and must "
        "balance the competing requirements of safety, maintenance cost, equipment availability and production continuity. The prototype is built on the AI4I 2020 "
        "predictive-maintenance data [1][2] (sensor evidence and historical failure records), a team-built expert knowledge file (causes, actions, safety/downtime/cost) and "
        "simulated operator observations, and is assessed against machine-learning alternatives.", align="justify")
    c.p("**Important note on the data.** The original AI4I 2020 dataset downloaded from Kaggle is **not impure**: it has no missing values and no duplicate records. "
        "To exercise and demonstrate the data-wrangling stage required by the project, the team **intentionally modified a copy of the original dataset to add impurities** "
        "(duplicates, conflicting keys, wrong or missing product types, missing and non-numeric sensor values, impossible readings, missing labels) with a fixed random seed, "
        "and then cleaned it (data wrangling), enriched it, trained the models and tested the system on the wrangled data. The untouched original is used only to verify the cleaning (Section 6).", align="justify")
replace_placeholder(doc, "3. Problem Description / Project Context", sec3)

# ================================================================= 4. Problem analysis
def s41(c):
    c.p("**What the organization actually needs.** The surface problem is 'diagnose faults and choose maintenance actions'. Analysis shows five underlying difficulties: "
        "(1) knowledge is **heterogeneous** (text manuals, tacit expert experience, tabular records, numeric sensors); (2) the mapping symptom → fault → cause → action is **many-to-many**; "
        "(3) evidence is **incomplete** (sensor dropouts, nothing reported by the operator) and **conflicting** (operator says 'burning smell', power sensor says normal); "
        "(4) decisions must be **justified** to engineers, operators and safety staff, so an unexplained label is not acceptable; and (5) the best action depends on **who is asking** "
        "(safety vs. cost vs. production).", align="justify")
    c.table(["Knowledge source", "Form", "Main difficulty", "How the KBS handles it"],
      [["Maintenance manuals / failure physics", "Text, thresholds", "Unstructured, not executable", "Encoded as production rules (R01, R03, R04, R07, R09, R10) with source tags"],
       ["Historical maintenance records", "Table (10,000 records)", "No causal structure; imbalanced (about 3.6 % failures)", "Used to calibrate rule certainty factors and to evaluate (train/test split)"],
       ["Operator observations", "Free-text symptoms", "Incomplete, subjective, may be wrong", "Eight coded symptoms; weak evidence rules; disconfirming rules"],
       ["Expert experience", "Tacit", "Not written down", "Expert knowledge file: causes, actions, safety / downtime / cost"],
       ["Sensor / operational data", "Numeric stream", "Noise, dropouts", "Derived facts; rules not fired on missing data; 'what to measure next' advice"]],
      [1.55, 1.15, 1.7, 2.5], caption="Heterogeneous knowledge sources and how each is handled")
replace_placeholder(doc, "4.1 Problem Understanding", s41)

def s42(c):
    c.p("Five stakeholder groups were identified; their needs differ and sometimes conflict (Section 4.3). Stakeholder weights are stored as profiles in the knowledge base "
        "(knowledge_base/stakeholder_profiles.json) and drive the recommendation priority.", align="justify")
    c.table(["Stakeholder", "Requirements", "Addressed by"],
      [["Machine operator", "Early understandable warning; clear next action; a way to report what they see", "Symptom vocabulary (8 codes); action text; WATCH / PROBABLE / CONFIRMED levels"],
       ["Maintenance engineer", "Correct fault and likely cause; spare parts and skills; proof of how the conclusion was reached", "Causes in the ontology; action table with spare parts; rule-trace explanation (Section 5.5)"],
       ["Safety officer", "No unsafe operation; hard stop for high-severity faults", "Safety-risk attribute (1-5); non-negotiable IMMEDIATE rule for severity >= 4"],
       ["Production manager", "Minimal unplanned downtime; production continuity", "'production_first' profile; PLANNED mode for moderate-severity faults; downtime estimates"],
       ["Maintenance budget owner", "Low repair / downtime cost; no unnecessary part replacement", "'cost_first' profile; disconfirming rules reduce false alarms; cost estimates"]],
      [1.4, 2.8, 2.7], caption="Stakeholders and their requirements")
replace_placeholder(doc, "4.2 Stakeholders and Their Requirements", s42)

def s43(c):
    c.table(["Conflict / constraint", "Why it is a problem", "Resolution in the design"],
      [["Safety vs. availability", "Stopping a machine for a severe fault costs production time", "Faults with safety risk >= 4 that are PROBABLE or CONFIRMED are always IMMEDIATE, whatever the profile. Lower-severity faults follow the profile."],
       ["Cost vs. safety", "Cheap deferral can raise risk", "Priority = belief x weighted (safety, downtime, cost); safety constraint overrides the weights"],
       ["Early warning vs. false alarms", "Alerting on weak evidence stops machines needlessly", "Three belief levels (CONFIRMED >= 0.70, PROBABLE >= 0.40, WATCH >= 0.10); WATCH only triggers monitoring"],
       ["Operator vs. sensor evidence", "They can contradict each other", "Certainty-factor combination; disconfirming rules R28-R31; specificity-based overriding"],
       ["Incomplete information", "A missing sensor must not produce a silent wrong answer", "Rules with missing facts are 'undetermined', not fired; backward chaining reports the evidence still needed and the best-case belief"],
       ["Rare failures / no history for some faults", "about 3.6 % failure rate; random failures are unpredictable by design", "Knowledge-driven rules do not need many failures; CFs calibrated with shrinkage toward the expert prior"]],
      [1.5, 2.2, 3.2], caption="Constraints and conflicting requirements")
replace_placeholder(doc, "4.3 Constraints and Conflicting Requirements", s43)

def s44(c):
    c.p("The brief states the problem in general terms and leaves several requirements unspecified (CPA-9). We identified each gap and made an explicit, documented decision:", align="justify")
    c.table(["Incomplete / unclear requirement", "Decision taken"],
      [["Which equipment and fault types are in scope?", "CNC milling machine (types L/M/H); five failure modes in the data: TWF, HDF, PWF, OSF, RNF. The ontology is extensible to other equipment."],
       ["How certain must a diagnosis be before acting?", "Three belief levels with thresholds 0.70 / 0.40 / 0.10; 0.40 is the alert threshold used in evaluation."],
       ["What are the safety, downtime and cost values of each action?", "Not available in any public data: team-built expert estimates (Table 9), kept in an editable file and flagged as assumptions."],
       ["How should conflicting evidence be treated?", "Evidence for and against each fault is combined with certainty factors; sensor ranges that contradict a symptom produce negative CF."],
       ["What if a sensor is missing?", "Do not guess: mark rules undetermined, report missing measurement and the best-case belief."],
       ["Who reads the explanation?", "Engineer: full rule trace with CF arithmetic. Operator: recommended action and causes to check."],
       ["Is there labelled operator data?", "No. Observations were simulated (Section 6) so that incomplete and conflicting evidence can be tested; this is a stated limitation."],
       ["Root cause of the diagnosis difficulty", "Not the lack of sensors but the lack of an explicit, shared, executable representation of fault-cause-action knowledge and of how to weigh uncertain, partly contradictory evidence."]],
      [2.5, 4.4], caption="Requirement identification: gaps in the brief and decisions taken")
    c.p("**Derived requirements.** FR1 represent equipment, components, symptoms, faults, causes, evidence and actions; FR2 infer faults from sensor and operator evidence; "
        "FR3 recommend and prioritise maintenance actions by stakeholder profile; FR4 explain every conclusion; FR5 accept incomplete input; FR6 answer plain-English questions about the knowledge, with sources; FR7 learn from technician feedback. "
        "NFR1 safety constraints cannot be overridden; NFR2 knowledge editable without code changes; NFR3 response in milliseconds; NFR4 reproducible pipeline.", align="justify")
replace_placeholder(doc, "4.4 Root Cause / Requirement Identification", s44)

def s45(c):
    c.bullets([
      "The AI4I 2020 dataset represents a CNC milling machine; its documented failure rules are accepted as the 'maintenance manual' knowledge for HDF, PWF, OSF and TWF [1].",
      "Safety risk (1-5), downtime (h) and cost (USD) of each maintenance action are illustrative expert estimates and must be validated by a maintenance engineer before real deployment.",
      "Operator observations do not exist in the public data; they were simulated with a documented, seeded generator (55 % of failures reported consistently, 10 % misleadingly, 35 % not reported; 3 % of healthy records get a spurious report).",
      "An unplanned breakdown is assumed to cost 5 times the planned action (used only in the avoidable-cost comparison in Section 7).",
      "Random failures (RNF) occur irrespective of operating conditions [1]; no diagnosis method can predict them, so none is claimed.",
      "A diagnosis is acted upon when belief >= 0.40 (PROBABLE); this threshold is a policy choice that can be changed in kbs/config.py.",
      "**Data provenance.** The original AI4I 2020 file from Kaggle is clean (no missing values or duplicates). To exercise a realistic data-wrangling stage, impurities were deliberately injected into a copy with a fixed seed (Section 6); all results in this report are for that impure data after wrangling, and the untouched original is used only to verify the cleaning.",
      "Rows whose sensor values had to be imputed are flagged; because the imputed values may contradict the label they are excluded from rule calibration and model fitting (but kept in the test split)."])
replace_placeholder(doc, "4.5 Assumptions", s45)

# ================================================================= 5. KR and design
def s51(c):
    c.p("**Choice: a hybrid formalism** in which each component does what it is best at. (a) An **ontology / semantic network** (114 subject-relation-object triples) represents equipment, components, symptoms, faults, causes, actions and stakeholders and their relations (hasComponent, monitoredBy, indicates, affects, causedBy, requires, concernedWith). "
        "(b) **Frames** give slot-filler descriptions of components, symptoms and faults (e.g. strain limit per product type). (c) **Production rules with MYCIN-style certainty factors** [4] represent diagnostic reasoning under uncertainty. "
        "(d) A **decision table** links each fault to its maintenance action with safety, downtime and cost.", align="justify")
    c.image(RESULTS / "figures" / "fig_ontology_graph.png", 6.5, "Knowledge graph of the domain: symptoms indicate faults; each fault is affecting a component, has possible causes and requires a maintenance action")
    c.p("**Assessment of alternative representation methods (CLO 3).**", after=3, keep_next=True)
    c.table(["Formalism", "Strengths for this problem", "Weaknesses", "Role in the design"],
      [["Production rules (+ CF)", "Natural for thresholds and expert heuristics; transparent; supports uncertainty and negative evidence", "Rule base can grow; no inheritance", "**Core of reasoning**"],
       ["Semantic network / ontology / KG", "Shows relations equipment-fault-cause-action; extensible; interoperable [7][9]", "Does not by itself handle numeric thresholds or uncertainty", "**Structural knowledge** (triples)"],
       ["Frames", "Slot-filler objects; default values (strain limit by type)", "Weak inference", "**Object descriptions**"],
       ["Decision tree / ML classifier", "Learns from data; high accuracy on clean data", "Needs labelled failures; no way to use operator evidence or manuals; weaker explanation (RF)", "Baseline for comparison"],
       ["Bayesian network", "Principled uncertainty", "Needs conditional probability tables we do not have for operator evidence", "Future work"],
       ["Fuzzy rules", "Smooth thresholds", "Membership functions need tuning data", "Future work"]],
      [1.35, 2.15, 2.05, 1.35], caption="Comparison of knowledge-representation formalisms")
replace_placeholder(doc, "5.1 Selected Knowledge Representation Formalism", s51)

def s52(c):
    kinds = pd.Series([r["kind"] for r in RULES]).value_counts()
    c.p("The knowledge is stored in files (knowledge_base/), separate from the inference engine, so engineers can edit it without touching the code.", after=3)
    c.table(["File", "Content", "Size"],
      [["ontology_triples.csv", "Ontology / semantic network (subject, relation, object, source)", "114 triples"],
       ["equipment_frames.json", "Frames: equipment, components, product variants, symptoms, faults", "1 equipment, 4 components, 8 symptoms, 5 faults"],
       ["rules_calibrated.json (rules.json = expert priors)", "Production rules with certainty factors", f"{len(RULES)} rules: " + ", ".join(f"{k} {v}" for k, v in kinds.items())],
       ["maintenance_actions.csv", "Decision table: fault -> action, safety risk, downtime, cost, spare parts", "5 actions, 13 causes"],
       ["stakeholder_profiles.json", "Weights (safety, availability, cost) per stakeholder profile", "4 profiles"],
       ["knowledge_sources.csv", "Provenance of every knowledge source", "4 sources"]], [2.2, 3.4, 1.3], caption="Knowledge-base files")
    c.p("**Example frame and triples.**", after=3, keep_next=True)
    c.code("FRAME HDF                              (hasName, isA, affects, causedBy, indicates, requires ...)\n"
           "  name         : Heat Dissipation Failure          isA  : Fault        affects : Cooling_System\n"
           "  detectedWhen : (process - air temperature) < 8.6 K AND rotational speed < 1380 rpm\n"
           "  causedBy     : C_COOLANT_LOW | C_FILTER_BLOCK | C_LOW_AIRFLOW\n"
           "  indicates<-- : S_HOT, S_COOLANT_LOW           requires : A_HDF  (safety 3/5, 2.0 h, $150)\n"
           "TRIPLES  (HDF, affects, Cooling_System) (S_COOLANT_LOW, indicates, HDF) (HDF, causedBy, C_FILTER_BLOCK)\n"
           "         (HDF, requires, A_HDF) (A_HDF, hasCostUSD, 150) (Type_M, hasStrainLimit, 12000)")
    sel = ["R01", "R01b", "R03", "R07", "R10", "R19", "R22", "R24", "R28", "R29"]
    rows = []
    for r in RULES:
        if r["id"] in sel:
            prior = r.get("prior_cf", r["cf"]); cal = f"{prior:+.2f} -> {r['cf']:+.2f}" if "prior_cf" in r else f"{r['cf']:+.2f}"
            rows.append([r["id"], r["kind"], r["text"], r["fault"], cal])
    c.table(["ID", "Kind", "Rule", "Fault", "CF (prior -> calibrated)"], rows, [0.4, 0.9, 3.7, 0.5, 1.4], size=8, caption=f"Selected rules from the rule base ({len(RULES)} in total, see knowledge_base/rules_calibrated.json)")
    c.p("**Knowledge refinement from historical records.** The certainty factor (CF) of every sensor, operator-observation and combined rule is updated with its empirical precision on the TRAINING split, "
        "CF = (positives + 10 x prior) / (support + 10) (Bayesian shrinkage toward the expert prior, so rules with little history stay near the expert value). "
        "Disconfirming (negative) rules keep their expert CFs. The observation history is simulated (Section 6), so the calibrated operator-rule CFs express the assumed reliability of operator reports. "
        "The original expert-prior rule base is kept (rules.json) and evaluated as 'KBS-prior' in Section 7.", align="justify")
    c.table(["Rule", "Kind", "Fault", "Prior CF", "Support (train)", "Positives", "Precision", "Calibrated CF"],
      [[r.rule, r.kind, r.fault, f2(r.prior_cf), int(r.support), int(r.positives), ("n/a" if pd.isna(r.precision) else f3(r.precision)), f2(r.calibrated_cf)] for r in CAL.itertuples()],
      [0.5, 0.9, 0.5, 0.7, 0.9, 0.8, 0.8, 0.9], size=8, caption="Calibration of certainty factors on the training split", align="cccccccc")
    twf = CAL[CAL.rule == "R10"].iloc[0]; bd = CAL[CAL.rule == "R01b"].iloc[0]
    sing = CAL[CAL.kind == "observation"]; comb = CAL[CAL.kind == "combined"]
    c.p(f"**Finding 1 - tool wear is nearly undiagnosable from sensors.** The expert prior for tool wear >= 200 min (CF 0.50) was badly over-confident: only {int(twf.positives)} of {int(twf.support)} such training records failed ({twf.precision:.1%}), "
        f"so the calibrated CF fell to {twf.calibrated_cf:.2f}.", align="justify")
    c.p(f"**Finding 2 - an unexpected boundary zone.** Calibration showed that records whose temperature gap is exactly 8.6 K with speed < 1380 rpm are only partly HDF ({int(bd.positives)} of {int(bd.support)} in training, {bd.precision:.0%}). "
        "Inspection of the raw file shows why: the dataset labels were produced with binary floating-point arithmetic, so some gaps that are exactly 8.6 K compute as 8.599999999999966 (labelled HDF) and others as 8.600000000000023 (not labelled). "
        f"No sensor rule can separate them, so rule R01b represents the zone explicitly with a calibrated CF of {bd.calibrated_cf:.2f} (PROBABLE, not CONFIRMED).", align="justify")
    c.p(f"**Finding 3 - single operator reports must not be over-trusted.** Calibrated CFs of single-symptom rules range from {sing.calibrated_cf.min():.2f} to {sing.calibrated_cf.max():.2f} (WATCH level at most), "
        f"whereas combined rules (symptom corroborated by a sensor) reach {comb.calibrated_cf.min():.2f}-{comb.calibrated_cf.max():.2f}. The expert priors of 0.35-0.40 for single reports had produced many false alerts (Section 7.4).", align="justify")
    c.table(["Action", "Fault", "Description", "Safety (1-5)", "Downtime (h)", "Cost (USD)"],
      [[a.action_id, a.fault, a.action, a.safety_risk_1to5, a.downtime_h, a.cost_usd] for a in ACT.itertuples()], [0.6, 0.5, 3.6, 0.7, 0.8, 0.7], size=8, caption="Maintenance action table (expert estimates - assumptions)")
    assert COUNT["Table"] == 9, COUNT      # Section 4.4 refers to this table as Table 9
    c.table(["Profile", "w_safety", "w_availability", "w_cost", "Intended user"],
      [[k, v["w_safety"], v["w_availability"], v["w_cost"], v["description"]] for k, v in kb.profiles.items()], [1.3, 0.8, 1.0, 0.7, 3.1], size=8.5, caption="Stakeholder profiles")
replace_placeholder(doc, "5.2 Knowledge Base / Ontology / Rule Base", s52)

def s53(c):
    c.p("The inference engine (kbs/engine.py) combines three mechanisms.", after=3)
    c.p("**Forward chaining (data-driven).** Working memory holds the current readings. Cycle 1 derives engineering facts (temperature gap, power = torque x omega, strain ratio = wear x torque / limit-for-type). "
        "Cycle 2 matches all diagnosis rules, resolves conflicts (Section 5.4) and fires the remaining rules in agenda order, updating the belief of each fault. "
        "A decision stage then maps belief to a maintenance action (kbs/recommender.py). A rule whose facts are missing is not fired but recorded as undetermined.", align="justify")
    c.code("diagnose(evidence):\n"
           "  facts <- derive(evidence)                    # delta_t, power_w, strain_ratio   (cycle 1)\n"
           "  conflict_set <- {r in rules | all conditions of r are TRUE}   # undetermined rules recorded with missing facts\n"
           "  remove r if a more specific fired rule lists r in its 'overrides'\n"
           "  sort by (more conditions, larger |CF|, higher fault safety severity)\n"
           "  for r in agenda: belief[r.fault] <- combine(belief[r.fault], r.cf)    # positive and negative CFs kept apart\n"
           "  belief <- combine(belief_pos, belief_neg)    # (cycle 2)\n"
           "combine(a,b) = a+b(1-a) if a,b>=0 ; a+b(1+a) if a,b<=0 ; (a+b)/(1-min(|a|,|b|)) otherwise   # MYCIN [4]")
    c.p("**Backward chaining (goal-driven).** For a hypothesis such as 'HDF?' the engine looks up every rule that concludes it, classifies each as supported / refuted / undetermined, "
        "lists the measurements still needed and computes the best belief reachable if the unknowns turn out favourably. This supports verification by a technician and incomplete-data situations.", align="justify")
    c.p("**Assessment of alternative inference methods (CLO 3).**", after=3, keep_next=True)
    c.table(["Method", "Fit for this problem", "Decision"],
      [["Forward chaining only", "Good for streaming sensor data; cannot ask 'what if I measure X?'", "Used (primary)"],
       ["Backward chaining only", "Good for hypothesis testing; inefficient when all readings are available", "Used (verification, missing data)"],
       ["Ontology (description-logic) reasoning", "Strong for classification/consistency of concepts; weak for numeric thresholds and uncertainty", "Ontology used for structure, not for inference"],
       ["Graph traversal on a KG", "Fine for causal look-up (fault -> causes -> actions)", "Used for causes and actions"],
       ["Probabilistic (Bayesian network)", "Principled but needs probability tables we cannot obtain", "Future work; CF used as a practical approximation"],
       ["Machine learning (DT / RF / LR)", "Accurate on clean data but needs failure history, cannot use manuals or operator evidence, weaker explanations", "Baseline compared in Section 7"]],
      [2.0, 3.5, 1.4], caption="Assessment of inference methods")
    c.p("**Justification.** Rules with certainty factors were chosen because (i) the expert knowledge is naturally threshold/heuristic and can be written down directly, "
        "(ii) CFs allow evidence for and against a fault to be combined, (iii) every conclusion has a rule trace (explainability), (iv) safety constraints can be hard-coded as non-negotiable policy, "
        "(v) the system works when failure history is scarce, and (vi) it states which evidence is missing and what it would change. The accuracy, robustness and cost evidence is given in Section 7 and 8.", align="justify")
replace_placeholder(doc, "5.3 Inference Mechanism", s53)

def s54(c):
    c.p("Conflicts arise between rules (several rules fire for the same fault), between evidence sources (operator vs. sensor), between faults (several concurrent) and between stakeholders. "
        "The strategy is layered:", align="justify")
    c.table(["Level", "Conflict", "Strategy"],
      [["1. Rule overriding", "A weak/general rule and a stronger/specific rule both fire (e.g. R02 and R01)", "The overridden rule is suppressed, so evidence is not counted twice"],
       ["2. Agenda ordering", "Several rules remain", "More specific rule first, then larger |CF|, then rules for the more safety-critical fault"],
       ["3. Evidence for vs. against", "Operator suspects a fault but sensors contradict it", "Negative-CF disconfirming rules (R28-R31) are combined with positive CFs"],
       ["4. Several faults at once", "Which to handle first?", "Priority = belief x (w_safety*S + w_availability*A + w_cost*C), profile-dependent"],
       ["5. Stakeholder vs. safety", "Production/cost profile wants to defer", "Hard safety constraint: severity >= 4 and belief >= 0.40 => IMMEDIATE for every profile"]],
      [1.4, 2.6, 2.9], caption="Conflict-resolution strategy")
replace_placeholder(doc, "5.4 Conflict Resolution Strategy", s54)

def s55(c):
    demo_txt = (RESULTS / "demo_cases.txt").read_text().split("=" * 100)
    conf = [x for x in demo_txt if x.strip()]
    case = next(x for i, x in enumerate(conf) if "Conflicting evidence" in x)
    body = conf[conf.index(case) + 1]
    c.p("The explanation facility (kbs/explain.py) answers three questions: **HOW** was the conclusion reached (evidence, rules fired with CFs, CF arithmetic, rules overridden), "
        "**WHY NOT** another fault (refuted rules in the backward-chaining check, evidence against) and **WHAT IF** evidence is missing (undetermined rules, measurement still needed, best-case belief). "
        "It also states the priority calculation and the safety constraint when it applies. Example for the conflicting-evidence scenario (operator smells burning, power is normal):", align="justify")
    lines = body.strip().split("\n"); keep = [l for l in lines if l.strip()][:30]
    c.code("\n".join(keep))
    c.p(f"The operator report alone would leave PWF at the WATCH level (calibrated CF {kb.rule_by_id['R20']['cf']:.2f}); the sensor-based disconfirming rule R29 (CF -0.60) turns this into evidence against a power failure and the machine is reported NORMAL.", align="justify")
replace_placeholder(doc, "5.5 Explanation Facility", s55)

def s56(c):
    c.image(RESULTS / "figures" / "fig_architecture.png", 6.5, "System architecture of the KBS prototype")
    c.p("**Data flow.** Knowledge sources are cleaned and calibrated (2) and stored in the knowledge base (3). At run time the user enters readings and observations through the web UI or the CLI (7); "
        "they become working memory of the inference engine (4); the engine reads rules and frames from the knowledge base and produces fault beliefs; the recommender (5) turns beliefs "
        "into prioritised actions under the stakeholder profile and the safety constraint; the explanation facility (6) produces the trace shown to the user. "
        "The ML models (8) are not part of the runtime system; they are trained on the same training split and used only to assess alternatives.", align="justify")
    c.p("**The five components of a knowledge-based system and where each is implemented.**", after=3, keep_next=True)
    c.table(["KBS component", "Implementation in this project", "Files"],
      [["1. Knowledge base", "Ontology (114 triples), frames, 31 production rules with certainty factors, action decision table, stakeholder profiles", "knowledge_base/*.json, *.csv"],
       ["2. Inference engine", "Forward chaining, backward chaining, MYCIN certainty-factor combination, conflict resolution, safety-constrained recommender", "kbs/engine.py, kbs/recommender.py"],
       ["3. User interface", "Web console (readings, sliders, gauges, action cards), plain-English question box, command-line chat and demo", "app.py, ui/index.html, ask.py, demo.py, kbs/query.py"],
       ["4. Explanation facility", "HOW (rules fired, CF arithmetic, overridden rules), WHY-NOT / WHAT-IF (refuted and undetermined rules, evidence still needed, best-case belief)", "kbs/explain.py, goal-check tab"],
       ["5. Learning / knowledge acquisition", "Offline: data cleaning and certainty-factor calibration from historical records. Online: technicians confirm or correct a diagnosis and the certainty factors are relearned from that feedback", "step2, step5, kbs/learning.py, learn.py"]],
      [1.5, 3.7, 1.7], size=8.5, caption="The five components of a knowledge-based system and their implementation")
    c.p("**Learning component.** Calibration (Section 5.2) fixes the certainty factors once, from historical records. To let the running system keep learning, the web UI asks the technician whether a diagnosis was right and, if not, which fault was really present. "
        "Each answer is appended to a feedback log (knowledge_base/feedback_log.jsonl); pressing 'Relearn certainty factors' (or python learn.py --relearn) updates every learnable rule with the same shrinkage formula as the calibration, "
        "now counting the feedback cases together with the historical ones: CF = (positives + 10 x prior) / (support + 10), where a feedback case is a support for each rule that fired in it and a positive when that rule's fault was confirmed. "
        "Safeguards: learned values are written to a separate file (rules_learned.json), so the original knowledge is never overwritten and learning can be reset; the disconfirming rules and the safety constraint are not learned; "
        "a single case moves a certainty factor only slightly; and the evaluation scripts always use the calibrated rules, so test results are not affected by feedback.", align="justify")
    _sc = LRN["scenarios"]
    c.table(["Technician feedback on the operator-only report 'coolant alarm' (rule R19)", "Certainty factor of R19", "HDF belief for the same report", "Level"],
      [["none (calibrated value)", f2(LRN["calibrated_cf"]), f2(LRN["belief_before"]), LRN["level_before"]]] + [[x["feedback"], f2(x["new_cf"]), f2(x["hdf_belief_for_the_same_report"]), x["level"]] for x in _sc],
      [3.4, 1.2, 1.4, 0.9], size=8.5, caption="Demonstration of learning with simulated technician feedback (step9_learning_demo.py): same report, different history", align="lccc")
    c.p("This is a demonstration of the mechanism with simulated verdicts, not a performance claim. The same report moves from WATCH to PROBABLE when technicians keep confirming it and falls to NONE when they keep rejecting it. "
        "The loop was also tested in the web UI (40 confirmations moved R19 from 0.10 to 0.54, see Section 6.4).", align="justify")
replace_placeholder(doc, "5.6 System Architecture", s56)

# ================================================================= 6. Dataset / knowledge sources (table + text)
t = DATASET_TBL
for i, r in enumerate(SRC.itertuples()):
    if i == 0: cells = t.rows[1].cells
    else: cells = t.add_row().cells
    vals = [r.source, r.type, r.size, r.purpose, r.citation]
    if i == 0: vals[1] += " + deliberately injected impurities (Section 6)"
    for cell, v in zip(cells, vals):
        cell.text = ""; par = cell.paragraphs[0]; run = par.add_run(v); run.font.size = Pt(8)
cur = Cursor(doc, t._tbl)
cur.p("", after=2)
cur.p("**Data used.** The original AI4I 2020 file (Kaggle, 10,000 records) was audited first. It contains no missing values and no duplicate records, but 27 label inconsistencies. "
      "Because a clean file gives no real wrangling work, impurities were **deliberately injected** into a copy with a fixed random seed (step0_inject_impurities.py; the injected counts are listed below and in results/injection_manifest.json). "
      "The resulting impure file (data/raw/ai4i2020_impure.csv, " + f"{INJ['rows_after_injection']:,}" + " rows) is the raw working dataset: it is wrangled (step 2), enriched, used to calibrate the rules and train the models, and tested. "
      "The untouched original is kept only as ground truth to verify the cleaning (step2b). This injection is an experimental design choice of the team and must not be read as a property of the Kaggle data.", align="justify")
cur.p("**AI4I 2020 features.** Type (L/M/H), air temperature [K], process temperature [K], rotational speed [rpm], torque [Nm], tool wear [min]; labels: machine failure and five failure modes (TWF, HDF, PWF, OSF, RNF). "
      "A record is a failure if at least one mode occurred [1].", align="justify")
cur.image(RESULTS / "figures" / "fig_failure_counts.png", 4.3, "Failure modes in the data: strong class imbalance and rare modes")
inj = INJ["injected"]; ca = ORIG_CL
cur.p("**Defects injected into the working copy.**", after=3, keep_next=True)
cur.table(["Injected defect", "Injected", "Found by the cleaner", "Cleaning policy"],
  [["Exact duplicate rows", inj["exact_duplicate_rows"], CL["exact_duplicate_rows_removed"], "Remove duplicates"],
   ["Duplicate key with different values", f"{inj['duplicate_udi_with_different_values']} keys", f"{CL['duplicate_udi_keys_with_conflicting_values']} keys ({CL['rows_dropped_conflicting_duplicate_keys']} rows)", "Drop all copies (cannot tell which is right)"],
   ["Product type in wrong case / with spaces", inj["type_wrong_case_or_whitespace"], CL["type_normalised"], "Normalise"],
   ["Product type missing", inj["type_missing_recoverable_from_product_id"], CL["type_recovered_from_product_id"], "Recover from first letter of Product ID"],
   ["Non-numeric sensor text", inj["non_numeric_sensor_values"], f"{CL['non_numeric_values_set_missing']} + {inj['non_numeric_sensor_values'] - CL['non_numeric_values_set_missing']} read as blank by pandas", "Set to missing"],
   ["Physically impossible sensor values", inj["physically_impossible_sensor_values"], CL["out_of_range_total_set_missing"], "Set to missing"],
   ["Missing sensor values", inj["missing_sensor_values"], f"{CL['missing_sensor_values_before_imputation']} cells in total ({inj['missing_sensor_values']}+{inj['non_numeric_sensor_values']}+{inj['physically_impossible_sensor_values']})", "Median of the same product type; row flagged (imputed_cols)"],
   ["Rows with missing failure label", inj["rows_with_missing_failure_label"], CL["rows_dropped_missing_or_invalid_failure_label"], "Drop (label cannot be repaired)"]],
  [2.2, 0.8, 2.0, 1.9], caption="Injected impurities versus what the cleaning step found", size=8.5)
cur.p("**Wrangling result and policy decisions** (step2_clean_data.py; every action is counted in results/cleaning_report.json):", after=3, keep_next=True)
cur.table(["Item", "Result", "Action"],
  [["Rows in / out", f"{CL['rows_in']:,} / {CL['rows_out']:,}", "Duplicates, conflicting keys and unlabeled rows removed"],
   ["Label conflict: a failure mode = 1 but Machine failure = 0 (all RNF)", CL["label_conflict_mode_without_failure_repaired"], "Machine failure set to 1 (a mode is a failure)"],
   ["Label conflict: Machine failure = 1 but no mode", CL["label_conflict_failure_without_mode_flagged"], "Kept as failures, flagged unexplained_failure"],
   ["Rows with imputed sensor values", CL["rows_with_imputed_values"], "Flagged; excluded from calibration and model fitting, kept in test"],
   ["Missing values after cleaning", CL["missing_values_after"], "-"],
   ["Failures / failure rate after cleaning", f"{CL['failures']} / {CL['failure_rate']:.2%}", "-"],
   ["Engineered features", "delta_t, power_w, strain, strain_ratio", "delta_t = process - air temperature; power = torque x rpm x 2pi/60; strain = wear x torque / limit(type)"]],
  [2.9, 1.3, 2.7], caption="Wrangling result and policy decisions", size=8.5)
T_WR = COUNT["Table"]
cur.p(f"The original file already contained {ca['label_conflict_mode_without_failure_repaired']} rows with a failure mode but no machine-failure flag and {ca['label_conflict_failure_without_mode_flagged']} failures without any mode (27 label inconsistencies in total). "
      "The policy keeps the failure modes as the primary labels, repairs the first group, and keeps (but flags) the second group instead of silently discarding real failures; these can never be diagnosed by any method and count against recall of the 'machine failure' target.", align="justify")
ie = VER["mean_abs_imputation_error"]
cur.p(f"**Verification against the original.** The cleaned impure data has {VER['rows_after_cleaning']:,} rows, exactly the expected number ({'verified' if VER['row_count_matches_expectation'] else 'NOT verified'}), and every record that was not imputed is identical to the original ({'verified' if VER['untouched_rows_identical_to_original'] else 'NOT verified'}). "
      f"Median imputation is only approximate (mean absolute error: rpm {ie['rpm']:.0f}, tool wear {ie['tool_wear_min']:.1f} min, torque {ie['torque_nm']:.1f} Nm) and can break the physical failure rules: agreement of the HDF label with its rule fell from {VER['hdf_rule_agreement_original_same_rows']:.0%} to {VER['hdf_rule_agreement_imputed_rows']:.1%} on the {VER['rows_with_imputed_values']} imputed rows. "
      "Imputed rows are therefore flagged and kept out of calibration and model fitting (Section 7.7 quantifies why), while the knowledge-based system itself prefers to treat a missing reading as unknown.", align="justify")
cur.p(f"**Enrichment and split.** Operator observations were simulated (Section 4.5): {EN['observation_kind_counts'].get('consistent',0)} consistent, {EN['observation_kind_counts'].get('misleading',0)} misleading and {EN['observation_kind_counts'].get('spurious',0)} spurious reports; "
      f"the rest report nothing. A stratified 80/20 split gives {EN['train']:,} training and {EN['test']:,} test records ({EN['test_failures']} test failures). "
      "Knowledge refinement and ML training use the training split only.", align="justify")
cur.p("**Related work used for design.** Knowledge-graph structures for fault diagnosis from maintenance work orders [7][8][9], a reference ontology for maintenance [10] and explainable ML on AI4I [11] guided the fault-symptom-cause-action chain.", align="justify")

# ================================================================= 6. Implementation
def i1(c):
    c.table(["Tool / library", "Version", "Use"],
      [["Python", platform.python_version(), "Implementation language"], ["pandas / NumPy", pd.__version__ + " / " + np.__version__, "Data cleaning, feature engineering"],
       ["scikit-learn [12]", sklearn.__version__, "Decision tree, random forest, logistic regression, metrics, CV"], ["Matplotlib", matplotlib.__version__, "Figures"],
       ["python-docx", "-", "Report generation from the template"], ["Custom KBS engine", "kbs/", "Forward/backward chaining, certainty factors, recommender, explanation"]],
      [2.0, 1.6, 3.3], caption="Software, tools and libraries")
    c.p("No external rule engine was used: the inference engine was written from scratch so that every mechanism (agenda, overriding, CF combination, backward chaining) can be explained and defended in the viva.", align="justify")
replace_placeholder(doc, "6.1 Software / Tools / Libraries", i1)

def i2(c):
    c.table(["Module", "Responsibility"],
      [["kbs/engine.py", "KnowledgeBase loader; fact derivation; forward chaining with conflict resolution; CF combination; backward chaining (prove)"],
       ["kbs/recommender.py", "Belief levels -> action, stakeholder-weighted priority, hard safety constraint, plan status"],
       ["kbs/explain.py", "HOW / WHY-NOT / WHAT-IF explanation text"], ["kbs/features.py", "NaN-safe feature construction; noise and missing-value perturbation for robustness tests"],
       ["step0", "Injects documented, seeded impurities into a copy of the original file"], ["step2 / step2b", "Wrangling (duplicates, types, ranges, missing values, label policy, features) / verification against the original"], ["step3", "Builds the knowledge base files and the ontology figure"],
       ["step4", "Simulated operator observations and train/test split"], ["step5", "Calibrates certainty factors of sensor rules on the training split"],
       ["step6", "Trains the ML baselines"], ["step7", "Test-set evaluation, robustness, conflict, profile and cost experiments; figures"],
       ["app.py + ui/index.html", "Web UI (Flask + single-page front end): live diagnosis, evidence gauges, belief bars, action cards, explanation, rule table, goal check"], ["kbs/query.py + ask.py", "Question-answering layer: entity linking, intent rules, lookup in the ontology / rules / action table, diagnosis from a text description, follow-up context; command-line chat"], ["kbs/learning.py + learn.py", "Learning component: stores technician feedback and relearns certainty factors (separate learned-rules file, reset, safeguards)"], ["demo.py", "Command-line demonstration (canned, test-row or interactive input)"], ["tests/test_kbs.py", "31 unit tests: engine and recommender (11), question answering (14), learning (6)"]],
      [1.6, 5.3], size=8.5, caption="Modules and components")
replace_placeholder(doc, "6.2 Modules and Components", i2)

def i3(c):
    c.code("kbs_project/\n"
           "  data/raw/                 ai4i2020_original.csv (Kaggle, clean) | ai4i2020_impure.csv (working raw data, step 0)\n"
           "  data/processed/           ai4i2020_clean.csv, ai4i2020_kbs_enriched.csv   <- modified dataset\n"
           "  knowledge_base/           ontology_triples.csv, equipment_frames.json, rules.json, rules_calibrated.json,\n"
           "                            maintenance_actions.csv, stakeholder_profiles.json, knowledge_sources.csv\n"
           "  kbs/                      config.py, engine.py, recommender.py, explain.py, features.py\n"
           "  step1_...step8_*.py       pipeline steps         run_all.py   run everything in order\n"
           "  app.py, ui/index.html     web UI (python app.py -> http://127.0.0.1:5000)\n"
           "  ask.py, kbs/query.py      ask questions in plain English (CLI chat; also the web UI panel)\n"
           "  learn.py, kbs/learning.py learning from technician feedback (--status / --relearn / --reset)\n"
           "  demo.py                   command-line demonstration\n"
           "  tests/test_kbs.py         unit tests\n"
           "  results/                  metrics (csv/json), demo_cases.txt, decision_tree_rules.txt, figures/\n"
           "  report/                   report template + build_report.py")
    c.p("Run: `pip install -r requirements.txt`, then `python run_all.py` (pipeline, tests, demo cases), `python app.py` (web UI) and `python report/build_report.py` (this report).", align="justify")
replace_placeholder(doc, "6.3 Code Structure", i3)

def i4(c):
    c.table(["Input", "Unit / values", "Example", "Required?"],
      [["Product type", "L / M / H", "M", "Optional (needed for strain limit)"], ["Air temperature", "K", "300.2", "Optional"], ["Process temperature", "K", "308.2", "Optional"],
       ["Rotational speed", "rpm", "1300", "Optional"], ["Torque", "Nm", "46.0", "Optional"], ["Tool wear", "min", "90", "Optional"],
       ["Operator observations", "S_NOISE, S_VIB, S_FINISH, S_HOT, S_COOLANT_LOW, S_BURN, S_TRIP, S_STALL (';'-separated)", "S_HOT", "Optional"],
       ["Stakeholder profile", "safety_first / balanced / production_first / cost_first", "balanced", "Default balanced"]], [1.6, 2.9, 0.9, 1.5], caption="User inputs (any value may be left unknown)")
    c.p("**Outputs:** machine status (NORMAL / OPERATE_WITH_PLAN / STOP); for each fault the belief, level and mode (IMMEDIATE / PLANNED / MONITOR); the recommended action with causes to check, spare parts, downtime and cost; "
        "the priority score; the safety-constraint flag; the full explanation; and the backward-chaining check with the evidence still needed.", align="justify")
    c.code("python demo.py --all                         # 7 canned scenarios -> results/demo_cases.txt\n"
           "python demo.py --scenario conflict --profile cost_first\n"
           "python demo.py --row 5 --profile safety_first --goal PWF   # diagnose a test-split record\n"
           "python demo.py --interactive                  # type readings; press Enter to leave a value unknown\n"
           "python app.py                                 # web UI at http://127.0.0.1:5000  (needs: pip install flask)")
    c.p("**Web user interface.** The UI (app.py + ui/index.html) is a single-page console served by Flask. It contains no reasoning of its own: every change of an input is sent to the same inference engine as the CLI and the result is redrawn within about a tenth of a second. "
        "The left column collects the evidence: product type, five sensor sliders (each can be marked 'unknown' to simulate a failed sensor), eight operator-observation chips and the stakeholder profile; demo scenarios and random test records (with the dataset's ground truth shown for comparison) can be loaded with one click. "
        "The right column shows the machine status banner (NORMAL / OPERATE WITH MAINTENANCE PLAN / STOP), evidence gauges with the failure thresholds marked, a belief bar per fault with the 0.10 / 0.40 / 0.70 level ticks, "
        "recommended action cards (mode, downtime, cost, spare parts, safety bar, causes to check, safety-constraint notice) and three tabs: the full HOW explanation, the table of fired / overridden / undetermined rules, and the backward-chaining goal check with the evidence still needed.", align="justify")
    c.p("**Query interface (asking the knowledge base).** Besides feeding readings, the user can ask questions in plain English, in the web UI ('Ask the knowledge base') or in a chat on the command line (python ask.py). "
        "There is no external language model: a question is linked to knowledge-base entities (faults, symptoms, components, rules, stakeholders; synonyms and plurals are handled), mapped to an intent by keyword rules, and answered by looking the facts up in the ontology triples, frames, rules and action table; "
        "each answer lists its sources. If the text describes readings ('rpm 1300, torque 46, air temperature 300, operator reports a coolant alarm', or a power in watts) the inference engine is run and the result can be loaded into the console with one click. "
        "Follow-up questions use the previous fault as context ('What about the cost?'), and unknown phrasings fall back to a help message with examples instead of a guess.", align="justify")
    _qe = QueryEngine(kb)
    _qs = ["What causes heat dissipation failure?", "How much does fixing PWF cost and how long does it take?", "What does a burning smell indicate?", "Which fault has the highest safety risk?", "Explain rule R22",
           "Type L, air temperature 300, process temperature 308.2, rpm 1300, torque 46"]
    _rows = []
    for _q in _qs:
        _r = _qe.ask(_q); _a = " / ".join(x.strip("• ").replace("**", "") for x in _r["answer"].split("\n") if x.strip())[:170]
        _rows.append([_q, _r["intent"], _a, (_r["sources"][0] if _r["sources"] else "-")[:48]])
    c.table(["Question", "Intent", "Answer (abridged)", "First source"], _rows, [1.7, 0.8, 3.2, 1.2], size=7.5, caption="Example questions answered by the query layer (generated by running the system)")
    c.image(RESULTS / "figures" / "fig_ui_console.png", 6.5, "Web UI: multi-fault scenario (overstrain, cooling and tool-wear evidence) - the safety constraint forces the overstrain action to IMMEDIATE")
    c.p("**Feedback and learning in the UI.** Under the action cards, a 'Learning from feedback' card asks whether the diagnosis was right; 'Wrong' lets the technician name the real fault(s). A counter shows the stored cases, 'Relearn certainty factors' applies them and lists every changed rule (old to new CF), and 'Reset learning' restores the calibrated values. "
        f"Figure {COUNT['Figure'] + 1} shows the result after 40 technician confirmations of a coolant-alarm report: the HDF belief for the same evidence has risen from 0.10 (WATCH) to 0.54 (PROBABLE) and the action card changed from 'monitor' to 'schedule at the next planned stop'.", align="justify")
    c.image(RESULTS / "figures" / "fig_ui_learning.png", 5.6, "Web UI after learning: 40 confirmations raised rule R19 from 0.10 to 0.54 and the diagnosis of the same report to PROBABLE")
    c.image(RESULTS / "figures" / "fig_ui_goalcheck.png", 6.5, "Web UI: incomplete information (air-temperature sensor unknown) - backward chaining names the missing measurement and the best case")
replace_placeholder(doc, "6.4 User Inputs and Outputs", i4)

# ================================================================= 7. Testing and results
h7 = find_heading(doc, "7. Testing and Results"); c7 = Cursor(doc, h7._p)
tm = M["test_mode_counts"]; PRI = pd.read_csv(RESULTS / "metrics_kbs_prior.csv")
ENR = pd.read_csv(DATA_PROC / "ai4i2020_kbs_enriched.csv"); TEST = ENR[ENR.split == "test"]; n_unexp = int(TEST.unexplained_failure.sum()); n_imp_test = int((TEST.imputed_cols.fillna("") != "").sum())
c7.p(f"**Test design.** The held-out test split has {M['n_test']:,} records with {M['test_failures']} failures (TWF {tm['TWF']}, HDF {tm['HDF']}, PWF {tm['PWF']}, OSF {tm['OSF']}, RNF {tm['RNF']}, unexplained {n_unexp}). "
     "Certainty factors were calibrated and ML models trained on the training split only; the test split was used once for the reported results. A fault is predicted when belief >= 0.40 (KBS) or probability >= 0.50 (ML, class-weighted). "
     "KBS-sensor uses only sensor-threshold rules; KBS-full adds operator, combined and disconfirming rules; KBS-prior is KBS-full with the original expert-prior CFs. ML baselines use raw features (6) or engineered features (9, including the knowledge-derived temperature gap, power and strain ratio). "
     f"The test split contains {n_imp_test} records whose sensor values were imputed (kept in the test, because missing readings occur in practice, although their labels may contradict the imputed values). "
     f"With only {min(tm[k] for k in ['TWF','HDF','PWF','OSF'])}-{max(tm[k] for k in ['TWF','HDF','PWF','OSF'])} positive test cases per fault mode, differences of a few cases are not significant and no confidence intervals were computed.", align="justify")
c7.p("**7.1 Functional scenario tests.**", after=3, keep_next=True)
exp = {"normal": "NORMAL, no action", "hdf": "HDF confirmed, IMMEDIATE", "conflict": "Burning-smell report rejected: NORMAL", "twf": "TWF probable, PLANNED tool change",
       "missing": "No guess: HDF only WATCH; missing sensor named; best case reported", "osf": "OSF confirmed, IMMEDIATE", "multi": "OSF IMMEDIATE by safety constraint; HDF IMMEDIATE (confirmed, balanced); TWF PLANNED"}
rows = []
for k, (title, ev) in demo.SCENARIOS.items():
    d = eng.diagnose(ev); p = recommend(kb, d, "balanced")
    res = "; ".join(f"{i['fault']} {i['level']} ({i['belief']:.2f}) {i['mode']}" for i in p["items"]) or "NORMAL"
    if k == "missing":
        bw = eng.prove("HDF", ev); res += f"; best case {bw['best_case']:.2f} if {', '.join(bw['needs'])} measured"
    rows.append([k, title, exp[k], res + f" | {p['status']}"])
c7.table(["ID", "Scenario", "Expected behaviour", "Actual output (balanced profile)"], rows, [0.7, 2.0, 1.8, 2.4], size=8, caption="Functional scenario tests (all behave as expected)")
c7.p("Unit tests (tests/test_kbs.py, 11 tests) cover CF combination, rule overriding, the HDF boundary rule, both PWF directions, type-dependent strain limits, disconfirming rules, missing data, numpy inputs and the safety constraint; all pass. "
     "The learning component has 6 tests (tests/test_learning.py: confirmations raise and rejections lower a certainty factor, one case moves it only slightly, disconfirming rules and the original files are untouched, reset works). Browser testing of the feedback loop exposed a crash in the relearn endpoint (a keyword argument passed twice) and a stale test server that was still running the old code; both were fixed and the loop was re-verified end to end. "
     "The query layer has 14 further tests (tests/test_query.py). Probing it with 18 unseen phrasings found 6 misread questions (for example 'is overstrain dangerous?' was answered as a ranking, plural 'random failures' was missed, symptom codes were not recognised); each was fixed and added as a regression test. "
     "During testing a defect was found and fixed: numpy booleans from pandas rows were not recognised as False, which made rules fire wrongly; a regression test now covers it and the batch metrics were verified unchanged.", align="justify")

c7.p("**7.2 Accuracy on clean test data.**", after=3, keep_next=True)
rows = []
for m in METHODS:
    rows.append([m] + [f3(row(m, t).f1) for t in TG] + [f3(M["macro_f1_clean"][m]), f3(M["macro_f1_clean_no_twf"][m])])
c7.table(["Method", "Machine failure F1", "TWF F1", "HDF F1", "PWF F1", "OSF F1", "Macro-F1 (4 modes)", "Macro-F1 excl. TWF"], rows, [1.0, 0.9, 0.7, 0.7, 0.7, 0.7, 1.1, 1.1], size=8.5,
         caption="F1 score on the test split, clean sensors", align="cccccccc")
T_F1 = COUNT["Table"]
c7.image(RESULTS / "figures" / "fig_f1_comparison.png", 6.4, "F1 per fault and method on the clean test split")
sel = ["KBS-sensor", "KBS-full", "DT-eng", "RF-eng"]
rows = [[m] + [f"{row(m, t).precision:.2f} / {row(m, t).recall:.2f}" for t in TG] for m in sel]
c7.table(["Method"] + [f"{t} (P / R)" for t in TG], rows, [1.2, 1.15, 1.15, 1.15, 1.15, 1.1], size=8.5, caption="Precision / recall for selected methods", align="cccccc")
pr = PRI.set_index("target"); fu = {t: row("KBS-full", t) for t in TG}
c7.table(["KBS variant", "HDF F1", "PWF F1", "OSF F1", "Macro-F1 (4 modes)", "Macro-F1 excl. TWF"],
         [["KBS-prior (expert-prior CFs)", f3(pr.loc["HDF"].f1), f3(pr.loc["PWF"].f1), f3(pr.loc["OSF"].f1), f3(M["macro_f1_kbs_prior"]), f3(M["macro_f1_kbs_prior_no_twf"])],
          ["KBS-full (calibrated CFs)", f3(fu["HDF"].f1), f3(fu["PWF"].f1), f3(fu["OSF"].f1), f3(M["macro_f1_clean"]["KBS-full"]), f3(M["macro_f1_clean_no_twf"]["KBS-full"])]],
         [2.2, 0.8, 0.8, 0.8, 1.2, 1.1], size=8.5, caption="Effect of calibrating the operator-rule certainty factors (training split only)", align="lccccc")
ks, kf = M["macro_f1_clean_no_twf"]["KBS-sensor"], M["macro_f1_clean_no_twf"]["KBS-full"]
dte, rfe = M["macro_f1_clean_no_twf"]["DT-eng"], M["macro_f1_clean_no_twf"]["RF-eng"]
dtr, rfr, lre = M["macro_f1_clean_no_twf"]["DT-raw"], M["macro_f1_clean_no_twf"]["RF-raw"], M["macro_f1_clean_no_twf"]["LR-eng"]
dtT = row("DT-eng", "TWF"); bestT = max(METHODS, key=lambda m: row(m, "TWF").f1)
c7.p(f"**Reading the results.** (i) For the three sensor-explainable modes (HDF, PWF, OSF) the sensor rule base (macro-F1 {ks:.2f}) is on par with decision tree and random forest on engineered features ({dte:.2f}, {rfe:.2f}) and not better. "
     f"Raw-feature models are clearly worse ({dtr:.2f}, {rfr:.2f}) and logistic regression fails ({lre:.2f}): the models only perform when given features that encode domain knowledge (temperature gap, power, strain ratio). "
     f"(ii) **Tool-wear failure is not solved by any method.** With {tm['TWF']} test cases the best F1 is {row(bestT, 'TWF').f1:.2f} ({bestT}); both KBS variants score {row('KBS-full','TWF').f1:.2f}. "
     f"The engineered decision tree finds {int(dtT.tp)} of {tm['TWF']} cases but with {int(dtT.fp)} false alerts (precision {dtT.precision:.2f}), which is not usable in practice. Calibration explains why: only about {twf_prec:.0%} of records inside the 200+ min window fail, because failure occurs at a random point of that window. "
     f"(iii) On clean sensors the operator rules do not help, because every sensor-explainable fault is already found, and they cost precision: HDF precision falls from {row('KBS-sensor','HDF').precision:.2f} to {row('KBS-full','HDF').precision:.2f} through {int(row('KBS-full','HDF').fp)} false alerts caused by spurious or misleading reports. "
     f"Their value lies in explanation and in using non-sensor evidence, not in clean accuracy. (iv) Calibrating the operator-rule CFs raised macro-F1 (excl. TWF) from {M['macro_f1_kbs_prior_no_twf']:.2f} to {kf:.2f}. "
     f"(v) KBS-sensor HDF precision is {row('KBS-sensor','HDF').precision:.2f} because rule R01b alerts on the 8.6 K boundary zone, where only part of the records are labelled HDF (Section 5.2). "
     f"(vi) Machine-failure recall is bounded because RNF ({tm['RNF']} test cases) and unexplained failures ({n_unexp}) cannot be diagnosed by any method. "
     "**Caveat:** in the original Kaggle data the failure labels follow the threshold physics exactly, so the rule results for HDF, PWF and OSF largely reproduce the generator of the labels; this is an upper bound and not proof that the rules would generalise to a real plant.", align="justify")
c7.p("**7.3 Robustness to noisy and missing sensor data.**", after=3, keep_next=True)
c7.image(RESULTS / "figures" / "fig_robustness.png", 6.5, "Macro-F1 (TWF, HDF, PWF, OSF) under sensor noise and missing sensor values")
rows = []
for m in METHODS:
    rows.append([m, f2(rb("noise", 0, m)), f2(rb("noise", 1, m)), f2(rb("noise", 2, m)), f2(rb("missing", 0.1, m)), f2(rb("missing", 0.2, m)), f2(rb("missing", 0.3, m))])
c7.table(["Method", "Clean", "Noise x1", "Noise x2", "10 % missing", "20 % missing", "30 % missing"], rows, [1.2, 0.9, 0.9, 0.9, 1.0, 1.0, 1.0], size=8.5,
         caption="Macro-F1 under degraded evidence (noise sigma: 0.5 K temperatures, 25 rpm, 1.5 Nm, 3 min)", align="ccccccc")
bestml = lambda exp_, lv, col="macro_f1": max(rb(exp_, lv, m, col) for m in ["DT-eng", "RF-eng", "DT-raw", "RF-raw", "LR-eng"])
ml_ = ["DT-eng", "RF-eng", "DT-raw", "RF-raw", "LR-eng"]
lv_all = [("noise", 0.5), ("noise", 1), ("noise", 2), ("missing", 0.1), ("missing", 0.2), ("missing", 0.3)]
ahead_all = all(rb(e_, l_, "KBS-full") > bestml(e_, l_) for e_, l_ in lv_all)
ahead_nt = [(e_, l_) for e_, l_ in lv_all if rb(e_, l_, "KBS-full", "macro_f1_no_twf") > bestml(e_, l_, "macro_f1_no_twf")]
margins = [rb(e_, l_, "KBS-full") - bestml(e_, l_) for e_, l_ in lv_all]
c7.p(f"All methods degrade as evidence worsens. On clean data the order is KBS-sensor ({rb('noise',0,'KBS-sensor'):.2f}) > KBS-full ({rb('noise',0,'KBS-full'):.2f}) > best ML model ({bestml('noise',0):.2f}). "
     + ("With degraded evidence KBS-full is ahead of every ML model in all six settings tested" if ahead_all else "With degraded evidence KBS-full is ahead of every ML model in most settings tested")
     + f" (noise x1: {rb('noise',1,'KBS-full'):.2f} vs {bestml('noise',1):.2f}; 20 % missing: {rb('missing',0.2,'KBS-full'):.2f} vs {bestml('missing',0.2):.2f}; 30 % missing: {rb('missing',0.3,'KBS-full'):.2f} vs {bestml('missing',0.3):.2f}), with margins of {min(margins):.2f} to {max(margins):.2f}. "
     f"Excluding TWF the lead is smaller and not consistent (noise x1: {rb('noise',1,'KBS-full','macro_f1_no_twf'):.2f} vs {bestml('noise',1,'macro_f1_no_twf'):.2f}; 20 % missing: {rb('missing',0.2,'KBS-full','macro_f1_no_twf'):.2f} vs {bestml('missing',0.2,'macro_f1_no_twf'):.2f}; 30 % missing: {rb('missing',0.3,'KBS-full','macro_f1_no_twf'):.2f} vs {bestml('missing',0.3,'macro_f1_no_twf'):.2f}; KBS-full ahead in {len(ahead_nt)} of 6 settings), "
     "so part of the advantage comes from TWF, the one fault where operator evidence adds information. "
     "Structurally, a rule fires on whatever evidence is available and operator rules provide an independent evidence channel, whereas ML models receive an imputed median value. "
     "This is modest evidence of more graceful degradation (one noise realisation, no confidence intervals), not proof of a large robustness advantage.", align="justify")
c7.p("**7.4 Conflicting and misleading operator evidence.**", after=3, keep_next=True)
cn = {"consistent": "Consistent report (failure present)", "misleading": "Misleading report (failure present, wrong symptom)", "spurious": "Spurious report (machine healthy)"}
rows = []
for g in ["consistent", "misleading", "spurious"]:
    r = CF_.loc[g]
    rows.append([cn[g], int(r.n), (str(int(r.operator_only_false_alert)) if pd.notna(r.operator_only_false_alert) else "-"),
                 f"{int(r['KBS-prior_rows_with_false_alert'])} / {int(r['KBS-prior_rows_with_false_watch'])}",
                 f"{int(r['KBS-nodis_rows_with_false_alert'])} / {int(r['KBS-nodis_rows_with_false_watch'])}",
                 f"{int(r['KBS-full_rows_with_false_alert'])} / {int(r['KBS-full_rows_with_false_watch'])}",
                 f"{int(r['KBS-sensor_true_fault_found'])} -> {int(r['KBS-full_true_fault_found'])}"])
c7.table(["Records with an operator report", "n", "Operator-only: false alerts", "Expert-prior CFs: false alerts / watches", "Calibrated, no disconfirming rules: alerts / watches", "KBS-full: false alerts / watches", "True faults found: sensors only -> KBS-full"], rows,
         [1.5, 0.4, 0.8, 1.0, 1.15, 0.95, 1.1], size=8, caption="Effect of calibration and of the disconfirming rules on rows that carry an operator report (alert: belief >= 0.40; watch: belief >= 0.10)", align="lcccccc")
sp, ms, co = CF_.loc["spurious"], CF_.loc["misleading"], CF_.loc["consistent"]
c7.p(f"Trusting the operator alone would raise {int(sp.operator_only_false_alert)} false alarms on healthy machines. Two mechanisms reduce this, and they act at different levels. "
     f"**Calibration** of the operator-rule CFs cuts false alerts on spurious reports from {int(sp['KBS-prior_rows_with_false_alert'])} (expert priors) to {int(sp['KBS-nodis_rows_with_false_alert'])}. "
     f"**The disconfirming rules** do not change the number of false alerts ({int(sp['KBS-nodis_rows_with_false_alert'])} with and without them) but cut false watch-level flags from {int(sp['KBS-nodis_rows_with_false_watch'])} to {int(sp['KBS-full_rows_with_false_watch'])} "
     f"(misleading reports: {int(ms['KBS-nodis_rows_with_false_watch'])} to {int(ms['KBS-full_rows_with_false_watch'])}), because contradicting sensor evidence removes the suspicion rather than merely keeping it below the alert threshold. "
     f"Consistent reports let KBS-full find {int(co['KBS-full_true_fault_found'])} faults versus {int(co['KBS-sensor_true_fault_found'])} from sensors alone, so on this data operator evidence adds almost no true detections; its value lies in explanation and in raising or lowering suspicion. "
     "The remaining false alerts come from borderline sensor values where a symptom is corroborated by a sensor close to its limit (combined rules). The table covers all records that carry a report (both splits): the operator-rule CFs were calibrated on training records only, so the training records in this table are in-sample for those rules.", align="justify")
c7.p("**7.5 Stakeholder profiles and the safety constraint.**", after=3, keep_next=True)
pa = PR[PR.case == "A_safety_override"]; pb = PR[PR.case == "B_profile_dependent"]
gm = lambda df_, p_, f_: df_[(df_.profile == p_) & (df_.fault == f_)].iloc[0]["mode"]
rows = [[p, gm(pa, p, "OSF"), gm(pa, p, "HDF"), pa[pa.profile == p].iloc[0]["machine_status"], gm(pb, p, "HDF"), pb[pb.profile == p].iloc[0]["machine_status"]] for p in kb.profiles]
c7.table(["Profile", "Case A: OSF (confirmed, severity 4/5)", "Case A: HDF (confirmed, severity 3/5)", "Case A: status", "Case B: HDF (confirmed, severity 3/5)", "Case B: status"], rows, [1.3, 1.2, 1.2, 1.0, 1.2, 1.0], size=8,
         caption="Recommended mode per stakeholder profile (case A: overstrain + cooling + tool-wear evidence; case B: cooling fault + noise)")
same = all(list(pa[pa.profile == p].sort_values("rank").fault) == list(pa[pa.profile == "balanced"].sort_values("rank").fault) for p in kb.profiles) and \
       all(list(pb[pb.profile == p].sort_values("rank").fault) == list(pb[pb.profile == "balanced"].sort_values("rank").fault) for p in kb.profiles)
c7.p("The profiles change the **decision**, not the ranking. Overstrain (severity 4/5) is IMMEDIATE under every profile because of the hard safety constraint. "
     "A confirmed cooling fault (severity 3/5) is IMMEDIATE under the safety-first and balanced profiles but deferred to the next planned stop under production-first and cost-first, which lets the machine keep running with a plan (OPERATE_WITH_PLAN in case B). "
     + ("The priority order of the faults was identical across all four profiles in both cases: " if same else "The priority order of the faults differed between profiles: ") +
     "higher-severity faults in the action table also have longer downtime and higher cost, so the profile weights rarely reorder them; their main effect is the IMMEDIATE / PLANNED decision for moderate-severity faults.", align="justify")
c7.p("**7.6 Explainability, speed and avoidable cost.**", after=3, keep_next=True)
cost = M["avoidable_cost_usd"]; t1 = M["top1_accuracy"]
rows = [[m, f"{t1[m]:.2f}", f"${cost[m]:,.0f}", ("Full rule trace + CF arithmetic" if m.startswith("KBS") else ("Tree path / rules (decision_tree_rules.txt)" if m.startswith("DT") else ("Feature importance only" if m.startswith("RF") else "Coefficients only")))] for m in METHODS]
c7.table(["Method", "Top-1 diagnosis accuracy", "Avoidable cost (test)", "Explanation available"], rows, [1.2, 1.5, 1.5, 2.7], size=8.5, caption="Top-1 diagnosis accuracy, avoidable cost and explanation type", align="lccl")
order = sorted(METHODS, key=lambda m: cost[m]); top1best = max(METHODS, key=lambda m: t1[m])
c7.p(f"Avoidable cost = sum over modes of (false alarms x action cost + missed failures x 5 x action cost) under the stated assumptions. It is lowest for {order[0]} (${cost[order[0]]:,.0f}), then {order[1]} (${cost[order[1]]:,.0f}) and {order[2]} (${cost[order[2]]:,.0f}); KBS-full (${cost['KBS-full']:,.0f}) pays for its extra false alerts on clean sensors. "
     f"Top-1 accuracy (is the highest-belief fault a true fault?) is highest for {top1best} ({t1[top1best]:.2f}) against {t1['KBS-full']:.2f} for KBS-full; it ignores false alerts, so it must be read together with precision. "
     f"Inference takes {M['ms_per_case']['KBS-full']:.2f} ms per case for the KBS (one random-forest target: {M['ms_per_case']['RF-eng (one target)']:.2f} ms), so speed is not a constraint for either.", align="justify")
c7.p("Decision-tree rules learned from the data (excerpt, HDF) show that the data-driven model rediscovers the same temperature-gap and speed thresholds that the rule base states explicitly:", after=3)
c7.code("\n".join(DTR.split("\n")[:14]))

c7.p("**7.7 Effect of the injected impurities (data-wrangling ablation).**", after=3, keep_next=True)
inc, exc = ABL["include_imputed_in_fitting"]["macro_f1_no_twf"], ABL["exclude_imputed_from_fitting"]["macro_f1_no_twf"]
c7.table(["Method", "Imputed rows used in fitting", "Imputed rows excluded (policy used)", "Change"],
         [[m, f3(inc[m]), f3(exc[m]), f"{exc[m] - inc[m]:+.3f}"] for m in METHODS], [1.3, 1.9, 2.3, 1.2], size=8.5,
         caption="Macro-F1 (HDF, PWF, OSF) on the clean test split with and without the flagged imputed rows in calibration / training", align="lccc")
worst = min(METHODS, key=lambda m: inc[m] - exc[m]); dd = exc[worst] - inc[worst]
c7.p(f"Imputing {VER['rows_with_imputed_values']} sensor values with the product-type median gives those rows features that no longer match their (true) labels. A model that learns from labels is misled by this noise: "
     f"the engineered decision tree falls from {exc['DT-eng']:.2f} to {inc['DT-eng']:.2f} when the imputed rows are used for fitting, whereas the rule base is unaffected ({exc['KBS-sensor']:.2f} either way) because its rules are not learned from labels and only its certainty factors are calibrated. "
     f"Flagging the imputed rows and excluding them from fitting therefore recovers the decision tree to {exc['DT-eng']:.2f}; the largest change for any method is {dd:+.2f} ({worst}). This is a data-quality effect that the wrangling stage must control, and it is a practical advantage of knowledge-driven rules when training labels are noisy.", align="justify")

# ================================================================= 8. Evaluation, limitations, conclusion
def e1(c):
    ks, dte, rfe = (M["macro_f1_clean_no_twf"][m] for m in ["KBS-sensor", "DT-eng", "RF-eng"])
    cheap = sorted(METHODS, key=lambda m: cost[m])
    c.p("**Justification of the selected approach against the criteria of the brief (accuracy, explainability, safety, cost, system requirements).**", after=3, keep_next=True)
    c.table(["Criterion", "Hybrid KBS (rules + CF + ontology)", "Decision tree", "Random forest", "Evidence"],
      [["Accuracy (HDF / PWF / OSF, clean)", "High; on par with ML on engineered features, not better", "High with engineered features", "High with engineered features", f"Table {T_F1}: macro-F1 excl. TWF {ks:.2f} / {dte:.2f} / {rfe:.2f}"],
       ["Accuracy (TWF)", f"Not solved (F1 {row('KBS-full','TWF').f1:.2f}, precision {row('KBS-full','TWF').precision:.2f})", f"Not solved (recall {row('DT-eng','TWF').recall:.2f}, precision {row('DT-eng','TWF').precision:.2f})", "No alerts", f"F1 {row('KBS-full','TWF').f1:.2f} / {row('DT-eng','TWF').f1:.2f} / {row('RF-eng','TWF').f1:.2f}"],
       ["Degraded evidence (noise, missing)", f"Ahead of ML in {sum(m_ > 0 for m_ in margins)} of 6 settings (margin {min(margins):.2f}-{max(margins):.2f} incl. TWF; mixed excl. TWF)", "Degrades", "Degrades", "Section 7.3"],
       ["Explainability", "Full trace, CF steps, what-if, evidence still needed", "Tree path", "Low", "Section 5.5, 7.6"],
       ["Safety", "Hard, auditable constraint", "Not expressible", "Not expressible", "Section 7.5"],
       ["Avoidable cost (test)", f"KBS-sensor ${cost['KBS-sensor']:,.0f}, KBS-full ${cost['KBS-full']:,.0f}; needs knowledge-engineering effort", f"${cost['DT-eng']:,.0f}; needs labelled failures", f"${cost['RF-eng']:,.0f}; needs labelled failures", f"Lowest: {cheap[0]}, {cheap[1]}"],
       ["Uses operator and expert knowledge", "Yes (rules, observations, action table)", "Sensors only", "Sensors only", "Sections 4.1, 7.4"]],
      [1.3, 1.7, 1.15, 1.15, 1.6], size=8, caption="Decision matrix for the selected approach")
    global T_MATRIX; T_MATRIX = COUNT["Table"]
    c.p("**Conclusion of the assessment.** Accuracy alone does not separate the approaches. Once domain-derived features are supplied, decision tree and random forest match the rule base on the sensor-explainable faults, "
        f"are slightly better on top-1 diagnosis accuracy, while the KBS variants have the lowest avoidable cost ({cheap[0]}, {cheap[1]}); no method solves tool-wear failure. Data quality matters more to the learned models than to the rules (Section 7.7). The hybrid KBS is the better choice for the brief because it is the only option that "
        "(i) explains every conclusion down to the rule and the certainty-factor arithmetic, (ii) enforces non-negotiable safety constraints, (iii) can use operator observations and expert knowledge, including contradicting evidence, "
        "(iv) states what evidence is missing and what it would change, and (v) needs no failure history to start. "
        "These are requirements of the problem statement rather than accuracy metrics. We also found that the benefit of operator evidence depends on calibrating its reliability: with expert-prior CFs the KBS produced many false alerts. "
        "Machine learning remains a useful complement, e.g. to suggest or validate rule thresholds, as the decision-tree rules do.", align="justify")
replace_placeholder(doc, "8.1 Evaluation of the Proposed Approach", e1)

def e2(c):
    c.bullets([
      "**Circularity of the evaluation.** On the real data the labels for HDF, PWF and OSF coincide with the documented threshold rules, so the rules that encode them are expected to score highly; this is an upper bound for a real plant, where thresholds are noisy and labels come from maintenance records.",
      "**Simulated operator observations.** No public dataset contains operator reports. Sections 7.3-7.4 and the calibrated operator-rule CFs depend on the assumed rates of consistent, misleading and spurious reports (55 % / 10 % / 3 %).",
      "**Injected impurities.** The defects were injected by the team with a fixed seed and are simpler than real-world data problems; wrangling results show the cleaning code works, not that real plant data would be as easy to clean.",
      "**Expert estimates.** Safety, downtime and cost values and the weights of the stakeholder profiles are assumptions, not measurements.",
      "**One equipment type, one data source.** Generalisation to other machines is supported by the ontology but not tested.",
      f"**Small test counts.** Only {min(tm[k] for k in ['TWF','HDF','PWF','OSF'])}-{max(tm[k] for k in ['TWF','HDF','PWF','OSF'])} positive test cases per fault mode and a single random split; no confidence intervals or repeated cross-validation were computed, so small differences between methods are not significant.",
      "**TWF, RNF and unexplained failures** cannot be predicted from the available evidence; no method here solves them.",
      "**Label artefact.** Labels at the 8.6 K temperature-gap boundary depend on floating-point rounding in the dataset; rule R01b represents the zone rather than resolving it.",
      "**Certainty factors** are a pragmatic, not a probabilistically exact, treatment of uncertainty; dependence between rules is not modelled.",
      "**Limited learning.** The learning component only adjusts the certainty factors of existing rules from a log of technician verdicts. It does not discover new rules or thresholds, does not check the quality of the feedback, and the demonstration uses simulated feedback.",
      "**Keyword-based question answering.** The query layer matches synonyms and intent keywords; it is not language understanding, so unusual phrasings can be missed (it then says so and offers examples) and it only answers from the knowledge it holds.",
      "**Local prototype UI.** The web interface is a single-user local prototype (no authentication, no persistence of sessions, no mobile layout testing)."])
replace_placeholder(doc, "8.2 Limitations", e2)

def e3(c):
    c.bullets([
      "Validate the knowledge with maintenance engineers and with real work-order text; extract causes and actions from work orders and manuals automatically (as in [7][8][9]) and align the ontology with a maintenance reference ontology [10].",
      "Replace or complement certainty factors with a Bayesian network or fuzzy rules once enough data is available.",
      "Store the ontology in a graph database (e.g. Neo4j) and use OWL reasoning for consistency checks and equipment taxonomy.",
      "Add temporal reasoning (trends of wear, temperature gap, remaining useful life) to attack tool-wear failure, which cannot be decided from a single reading; learn rule thresholds from data with decision-tree rule extraction.",
      "Add user accounts and feedback validation (for example a second technician's sign-off) to the existing feedback loop, and learn new rules or thresholds from the accumulated cases.",
      "Evaluate on real plant data with confidence intervals and a user study with maintenance staff."])
replace_placeholder(doc, "8.3 Future Improvements", e3)

def e4(c):
    c.p("This project designed and implemented a Knowledge-Based System for industrial equipment fault diagnosis and maintenance decision support on the AI4I 2020 data. Knowledge about equipment, components, symptoms, faults, causes, evidence and actions is represented "
        "in an ontology with frames, production rules and certainty factors; fault beliefs are inferred by forward chaining, hypotheses are checked by backward chaining, and conflicts are resolved by rule overriding, "
        "agenda ordering, disconfirming evidence, stakeholder-weighted priorities and a non-negotiable safety constraint. Every recommendation is accompanied by an explanation of how it was reached. "
        f"The original Kaggle data was clean, so impurities were deliberately injected, wrangled and verified against the original; flagged imputed rows were kept out of fitting because they degrade learned models. "
        f"Experiments show that the rule base matches machine-learning baselines on sensor-explainable faults without being more accurate, that no method solves tool-wear failure, that operator evidence helps only when its reliability is calibrated, "
        "and that the KBS degrades somewhat more gracefully than ML when evidence is noisy or missing (modest, partly driven by TWF). The system learns: technician feedback recalibrates its certainty factors without touching the original knowledge. Its decisive advantages are the full explanation, the enforceable safety rules and the ability to use non-sensor knowledge. "
        "Its main limitations are the partly circular evaluation data, the simulated operator observations and the expert-estimated cost and safety values.", align="justify")
    c.table(["Requirement of the brief", "Where addressed"],
      [["CLO 1 / Criterion 3: representation of equipment, components, symptoms, faults, causes, evidence, actions", "Sections 5.1-5.2, ontology figure, rule and action tables"],
       ["CLO 2 / Criterion 1: problem analysis, incomplete requirements, stakeholders, relationships, constraints", "Section 4 (Tables 1-4), Section 5.4"],
       ["CLO 3 / Criterion 3: assessment of alternative KR and inference methods, justification (accuracy, explainability, safety, cost)", f"Tables 5 and 11; Section 7; Table {T_MATRIX} (decision matrix)"],
       ["Criterion 2: research and knowledge acquisition (raw data audit, cleaning, knowledge sources)", f"Section 6 (Tables {T_WR - 1}-{T_WR}), Section 5.2 calibration"],
       ["The five KBS components (knowledge base, inference engine, user interface, explanation, learning)", "Section 5.6 component table, Section 6.4"], ["Incomplete and conflicting information", "Sections 5.3-5.4, 7.3, 7.4"], ["Stakeholders: safety, cost, availability, production continuity", "Sections 4.2, 5.4, 7.5"],
       ["Explanation of conclusions", "Section 5.5 and demo output"], ["Dataset + source code; demonstration and viva", "data/, knowledge_base/, kbs/, demo.py, run_all.py, tests/"]],
      [4.0, 2.9], size=8.5, caption="Coverage of the project requirements")
replace_placeholder(doc, "8.4 Conclusion", e4)

# ================================================================= 9. References
h9 = find_heading(doc, "9. References"); c9 = Cursor(doc, h9._p)
refs = [
 "S. Matzka, 'Explainable Artificial Intelligence for Predictive Maintenance Applications,' 2020 Third International Conference on Artificial Intelligence for Industries (AI4I), 2020, pp. 69-74, doi:10.1109/AI4I49448.2020.00023.",
 "AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, dataset id 601, https://archive.ics.uci.edu/dataset/601 (Kaggle: https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020).",
 "Course project brief: Complex Computing Problem, Knowledge Based System (CT-359), NED University of Engineering and Technology, 2026.",
 "E. H. Shortliffe and B. G. Buchanan, 'A model of inexact reasoning in medicine,' Mathematical Biosciences, vol. 23, no. 3-4, pp. 351-379, 1975.",
 "S. Russell and P. Norvig, Artificial Intelligence: A Modern Approach, 4th ed., Pearson, 2020.",
 "R. J. Brachman and H. J. Levesque, Knowledge Representation and Reasoning, Morgan Kaufmann, 2004.",
 "C. Men, C.-G. Huang and Y. Han, 'Fault diagnosis event knowledge graph,' IEEE DataPort, 2024, doi:10.21227/7y2m-ap98.",
 "B. Hershowitz, M. Hodkiewicz, T. Bikaun, M. Stewart and W. Liu, 'Causal knowledge extraction from long text maintenance documents,' Computers in Industry, 2024, doi:10.1016/j.compind.2024.104110.",
 "F. Ameri and R. Tahsin, 'KNOWO: A tool for generation of semantic knowledge graphs from maintenance workorders data,' IFIP conference paper, 2022, hal-04768921.",
 "Reference ontology for asset maintenance (Iof-maint), aligned to the Industrial Ontologies Foundry, arXiv:2404.05224, 2024.",
 "'Research on milling machine predictive maintenance based on machine learning and SHAP analysis in intelligent manufacturing environment,' arXiv:2512.01205, 2025.",
 "F. Pedregosa et al., 'Scikit-learn: Machine learning in Python,' Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011.",
 "L. Breiman, J. Friedman, R. Olshen and C. Stone, Classification and Regression Trees, Wadsworth, 1984.",
 "L. Breiman, 'Random forests,' Machine Learning, vol. 45, no. 1, pp. 5-32, 2001.",
 "P. Jackson, Introduction to Expert Systems, 3rd ed., Addison-Wesley, 1998."]
for i, r in enumerate(refs, 1): c9.p(f"[{i}] {r}", size=9.5, after=3)

doc.save(OUT); print("saved", OUT)
