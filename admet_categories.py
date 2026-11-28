"""ADMET buckets (A, D, M, E, T) for model properties.

A property is placed by keyword rules on its name, so new models land in a bucket without any setup.
Overrides chosen in the app are stored per property name in models/admet_categories.json and apply to
every model of that property, including ones trained later.
"""
import json
import re

CATEGORIES = {
    # letter: (name, header colour, cell tints cycled across the bucket's columns)
    "A": ("Absorption", "#1f77b4", ["#dbe9f6", "#c6dbef"]),
    "D": ("Distribution", "#2ca02c", ["#dff2dc", "#c7e9c0"]),
    "M": ("Metabolism", "#e6750a", ["#fde9d4", "#fdd0a2"]),
    "E": ("Excretion", "#7b4fb3", ["#ebe3f5", "#dadaeb"]),
    "T": ("Toxicity", "#d62728", ["#fbe0de", "#fcbba1"]),
    "Other": ("Other", "#7f7f7f", ["#f0f0f0", "#e3e3e3"]),
}
ORDER = list(CATEGORIES)

# Checked in this order: the first matching bucket wins (e.g. "hepatocyte CLint" is M, not E)
RULES = [
    ("T", r"herg|tox|ames|dili|cytotox|ld50|carcino|mutagen|cardio|hepatotox|kcnh2|nav1|cav1"),
    ("M", r"clint|microsom|hepatocyte|\b[hmrd]lm\b|cyp|metab|s9|t1/2 ?mic|stability"),
    ("E", r"excret|renal|urine|bile|biliar|half.?life|t1/2|clearance|\bcl\b|\bcl_|oct2|\bmate\b"),
    ("D", r"ppb|protein.?bind|binding|bound|\bfu\b|\bvd|vdss|bbb|brain|kp,?uu|\bmbpb|\bmgmb|tissue"),
    ("A", r"caco|papp|permeab|efflux|pampa|mdck|solub|ksol|logd|logp|pka|hia|absorp|bioavail|p-?gp"),
]


def guess(prop):
    name = prop.lower()
    for letter, pattern in RULES:
        if re.search(pattern, name):
            return letter
    return "Other"


def load_overrides(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return {}


def save_overrides(path, overrides):
    path.write_text(json.dumps(dict(sorted(overrides.items())), indent=2))


def category(prop, overrides):
    letter = overrides.get(prop)
    return letter if letter in CATEGORIES else guess(prop)
