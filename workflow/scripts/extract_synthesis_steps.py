#!/usr/bin/env python3
"""Split synthesis_procedures.csv into structured input->operation->output tables.

Outputs (append-only, stable keys):
  02_extracted/synthesis_steps.csv     one row per operation step
  02_extracted/synthesis_reagents.csv  one row per reagent/amount mention

Step actions are classified by verb; reagents by "name (amount unit)" patterns
with a coarse role guess (solvent/reactant/base/acid/catalyst).
"""
import csv
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "02_extracted", "synthesis_procedures.csv")
OUT_STEPS = os.path.join(ROOT, "02_extracted", "synthesis_steps.csv")
OUT_REAG = os.path.join(ROOT, "02_extracted", "synthesis_reagents.csv")

# ordered: first matching verb wins
ACTIONS = [
    ("device_fabrication", r"spin[- ]?coat|doctor[- ]?blade|drop[- ]?cast|blade coat|spray coat|thermal evaporat|antisolvent|vacuum deposit|sputter"),
    ("annealing", r"anneal\w*|post[- ]?anneal|thermal treatment|heat treatment"),
    ("crystallization", r"crystalliz|recrystalliz|slow evaporation|evaporat\w+ to dryness|allow\w* to (stand|evaporate)|left to evaporate"),
    ("precipitation", r"precipitat"),
    ("filtration", r"filter|filtrat"),
    ("washing", r"wash|rinsed? with"),
    ("drying", r"\bdried?\b|drying|oven|vacuum dry|lyophiliz"),
    ("cooling", r"cool(?:ed|ing)? (?:to|in|at|slowly)|ice bath|ice-cold|refrigerat"),
    ("heating", r"heat(?:ed|ing)? (?:at|to|under|in)|reflux|stirred? at \d|maintained at \d|warmed"),
    ("stirring", r"stir(?:red|ring)?|agitat"),
    ("addition", r"add(?:ed|ing)?|dropwise|portioned|introduced|charged"),
    ("dissolution", r"dissolv|suspension|suspend|solution of"),
    ("centrifugation", r"centrifug"),
    ("sonication", r"sonicat"),
    ("storage", r"stored|kept under|left under"),
    ("weighing", r"weighed|weighted"),
    ("extraction", r"extract|partition|separatory"),
    ("product_isolation", r"yield|obtained as|isolated as|afforded|gave"),
]
ACTION_RES = [(k, re.compile(v, re.I)) for k, v in ACTIONS]

AMT_RE = re.compile(
    r"([\d]+(?:\.\d+)?)\s*(mg|g|μg|ug|kg|mmol|mol|μL|uL|mL|L|eq|equiv|%|°C|h|min)\b"
)
# "Name (12.3 mg, 0.05 mmol)" or "Name (5 mL)" — name chunk before paren
REAG_RE = re.compile(
    r"([A-Z][A-Za-z0-9()\[\],.\-\+ ]{1,70}?)\s*\(([^()]{1,60})\)"
)
ROLE_WORDS = {
    "solvent": re.compile(r"(?i)\b(solvent|in methanol|in ethanol|in water|in THF|in toluene|in DMF|in acetonitrile|in DCM|in dichloromethane|in chloroform|in acetone|in ethyl acetate|in hexane|in isopropanol)\b"),
    "base": re.compile(r"(?i)\b(base|NaOH|KOH|Et3N|triethylamine|DIPEA|pyridine|Na2CO3|K2CO3|NaHCO3|ammonia)\b"),
    "acid": re.compile(r"(?i)\b(acid|HCl|HBr|HI|H2SO4|TFA|acetic acid|trifluoroacetic)\b"),
    "catalyst": re.compile(r"(?i)\b(catalyst|cat\.|Pd\(|PdCl|Ni\(|CuI|copper iodide)\b"),
}
SOLVENT_NAMES = {
    "methanol", "ethanol", "isopropanol", "propanol", "butanol", "water",
    "dichloromethane", "chloroform", "acetonitrile", "acetone", "ethyl acetate",
    "diethyl ether", "thf", "tetrahydrofuran", "toluene", "benzene", "hexane",
    "pentane", "dmf", "dimethylformamide", "dmso", "nmp", "methoxyethanol",
    "ethylene glycol", "glycerol", "petroleum ether", "cyclohexane", "dioxane",
    "diglyme", "ethyl ether",
}


def split_sentences(text):
    # crude sentence split on '. ' / '; ' / ' and then ' boundaries kept as clauses
    parts = re.split(r"(?<=[.;])\s+|,\s+and\s+then\s+", text)
    return [p.strip(" .;") for p in parts if len(p.strip()) > 15]


def classify_action(sent):
    for name, rx in ACTION_RES:
        if rx.search(sent):
            return name
    return "other"


def step_conditions(sent):
    t = re.search(r"(\d{1,3}(?:\.\d+)?)\s*°C", sent)
    h = re.search(r"(\d+(?:\.\d+)?)\s*(h|hr|hrs|hours?|min|mins|minutes?)\b", sent, re.I)
    a = re.search(r"\b(argon|nitrogen|N2|Ar\b|glovebox|glove box|vacuum|air)\b", sent, re.I)
    return {
        "temp_C": t.group(1) if t else "",
        "time": (h.group(1) + h.group(2).lower()) if h else "",
        "atmosphere": a.group(1).lower() if a else "",
    }


def is_solvent_name(name):
    n = name.strip().lower()
    return n in SOLVENT_NAMES or any(n.endswith(" " + s) for s in SOLVENT_NAMES)


def classify_role(name, inner):
    for role in ("solvent", "catalyst", "base", "acid"):
        rx = ROLE_WORDS[role]
        if rx.search(name) or rx.search(inner):
            return role
    if is_solvent_name(name.split()[-1] if name.split() else ""):
        return "solvent"
    if re.search(r"\d+\s*(eq|equiv)", inner, re.I):
        return "reactant"
    return "reagent"


def load_existing(path, key):
    ids = set()
    if os.path.exists(path):
        with open(path, newline="", encoding="utf8") as f:
            for r in csv.DictReader(f):
                ids.add(r[key])
    return ids


def main():
    with open(SRC, newline="", encoding="utf8", errors="replace") as f:
        src_text = f.read().replace("\x00", "")
    import io
    rows = list(csv.DictReader(io.StringIO(src_text)))
    have_steps = load_existing(OUT_STEPS, "step_key")
    have_reag = load_existing(OUT_REAG, "reag_key")
    n_steps = n_reag = 0

    new_steps_file = not os.path.exists(OUT_STEPS)
    new_reag_file = not os.path.exists(OUT_REAG)
    step_f = open(OUT_STEPS, "a", newline="", encoding="utf8")
    reag_f = open(OUT_REAG, "a", newline="", encoding="utf8")
    sw = csv.DictWriter(step_f, fieldnames=[
        "step_key", "synth_id", "paper_id", "step_no", "phase", "action",
        "process_class", "object_text", "temp_C", "time", "atmosphere", "quote"])
    rw = csv.DictWriter(reag_f, fieldnames=[
        "reag_key", "synth_id", "paper_id", "reag_no", "name", "amounts",
        "role", "quote"])
    if new_steps_file:
        sw.writeheader()
    if new_reag_file:
        rw.writeheader()

    # action -> coarse phase -> process class (chemical synthesis vs physical
    # device processing; 'other' stays unclassified rather than guessed)
    PHASE = {
        "device_fabrication": "deposition", "annealing": "annealing",
        "dissolution": "dissolution", "addition": "reaction",
        "stirring": "reaction", "heating": "reaction", "cooling": "reaction",
        "sonication": "reaction", "centrifugation": "reaction",
        "precipitation": "workup", "filtration": "workup", "washing": "workup",
        "drying": "workup", "extraction": "workup", "crystallization": "crystallization",
        "storage": "storage", "weighing": "setup", "product_isolation": "product",
        "other": "reaction",
    }
    PHYSICAL_ACTIONS = {"device_fabrication", "annealing"}

    def pclass_of(action):
        if action in PHYSICAL_ACTIONS:
            return "physical"
        return "chemical" if action != "other" else "unclassified"

    for r in rows:
        sid = r["synth_id"]
        text = r["procedure_text"]
        if not text:
            continue
        sents = split_sentences(text)
        # --- steps ---
        step_no = 0
        seen_actions = []
        for sent in sents:
            action = classify_action(sent)
            if action == "other" and len(seen_actions) > 3:
                continue
            seen_actions.append(action)
            step_no += 1
            key = f"{sid}:s{step_no:02d}"
            if key in have_steps:
                continue
            cond = step_conditions(sent)
            sw.writerow({
                "step_key": key, "synth_id": sid, "paper_id": r["paper_id"],
                "step_no": step_no, "phase": PHASE.get(action, "reaction"),
                "action": action, "process_class": pclass_of(action),
                "object_text": sent[:300],
                "temp_C": cond["temp_C"], "time": cond["time"],
                "atmosphere": cond["atmosphere"], "quote": sent[:300],
            })
            have_steps.add(key)
            n_steps += 1
        # --- reagents ---
        reag_no = 0
        for m in REAG_RE.finditer(text):
            name, inner = m.group(1).strip(" ,.;"), m.group(2).strip()
            # inner must contain at least one amount
            if not AMT_RE.search(inner):
                continue
            # trim leading clause: keep only the chemical noun phrase right
            # before the parenthesis ("... dissolving 1 mmol of MnBr2 (214.7 mg)")
            name = re.split(
                r"(?i)\b(?:of|in|and|with|by|for|to|from|into|using|onto|onto|"
                r"dissolv\w+|add\w+|mix\w+|stir\w*|heat\w*|cool\w*|contain\w+|"
                r"consist\w+|comprised?|equipped|charged|placed|dropped|"
                r"introduced|obtained|synthesi\w+|prepared|gave|afforded)\s+",
                name,
            )[-1].strip(" ,.;:—-")
            if len(name) > 60:
                name = name[-60:].lstrip(" ,.;:—-")
            # name must look chemical-ish
            if (len(name) < 2 or not re.search(r"[A-Za-z]", name)
                    or name.lower().startswith(("the ", "and ", "was ", "were ", "a ", "an "))
                    or name.lower() in ("mmol", "mol", "mg", "ml", "g", "l")):
                continue
            reag_no += 1
            key = f"{sid}:r{reag_no:02d}"
            if key in have_reag:
                continue
            role = classify_role(name, inner)
            amounts = ";".join(f"{a.group(1)}{a.group(2)}" for a in AMT_RE.finditer(inner))[:120]
            rw.writerow({
                "reag_key": key, "synth_id": sid, "paper_id": r["paper_id"],
                "reag_no": reag_no, "name": name[:120], "amounts": amounts,
                "role": role, "quote": text[max(0, m.start() - 40):m.end() + 20][:200],
            })
            have_reag.add(key)
            n_reag += 1

    step_f.close()
    reag_f.close()
    print(f"new steps: {n_steps} | new reagents: {n_reag}")


if __name__ == "__main__":
    main()
