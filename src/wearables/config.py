"""Study definition: device groups, time window, problem-code sets and the label taxonomy.

Groups are defined by FDA product code (and brand where a code mixes device designs), not by
manufacturer, because MAUDE reports cannot support rate comparisons between brands.
"""

from __future__ import annotations

START_DATE = "20190101"
END_DATE = "20261130"
YEARS = list(range(2019, 2027))  # 2026 is partial (through 30 Nov)

GROUPS: dict[str, dict] = {
    "cgm_rx": {
        "label": "Prescription CGM",
        "search": "device.device_report_product_code:(QBJ+QLG+PZE+PQF)",
        "wear_days": "10-15",
        "note": "Factory-calibrated continuous glucose monitors (Dexcom G6/G7, FreeStyle Libre 2/3 and others).",
    },
    "cgm_otc": {
        "label": "Over-the-counter CGM",
        "search": "device.device_report_product_code:SAF",
        "wear_days": "14-15",
        "note": "Glucose biosensors sold without prescription since 2024 (Stelo, Lingo), used for wellness and sport as well as diabetes.",
    },
    "patch_pump": {
        "label": "Patch insulin pump",
        "search": "device.device_report_product_code:(QFG+LZG)+AND+device.brand_name:omnipod",
        "wear_days": "3",
        "note": "Tubeless pumps where the whole pump is held on the skin by adhesive (Omnipod).",
    },
    "tubed_pump": {
        "label": "Tubed insulin pump",
        "search": "device.device_report_product_code:(QFG+LZG+OYC)+AND+NOT+device.brand_name:omnipod",
        "wear_days": "2-3 (infusion set)",
        "note": "Pumps worn on a belt with an adhesive infusion set at the skin (Tandem, Medtronic and others).",
    },
    "ecg_patch": {
        "label": "ECG monitoring patch",
        "search": "device.device_report_product_code:(DSH+QYX)",
        "wear_days": "up to 14",
        "note": "Single-use adhesive heart-rhythm monitors (Zio and similar).",
    },
}

DATE_FILTER = f"date_received:[{START_DATE}+TO+{END_DATE}]"

# Device problem codes that describe the device coming off the skin.
ADHESION_PROBLEM_CODES = [
    "Detachment of Device or Device Component",
    "Detachment Of Device Component",
    "Loss of or Failure to Bond",
]

# Patient-problem terms that count as skin findings (matched case-insensitively against the
# FDA patient-problem vocabulary returned for each group).
SKIN_PROBLEM_PATTERN = (
    r"skin|rash|erythema|blister|itch|prurit|dermatitis|urticaria|hives|allerg|"
    r"irritation|abrasion|scar|wound|ulcer|inflammation|swelling|burn"
)

# Narrative terms used to select the text sample of adhesion/skin candidate reports.
CANDIDATE_TERMS = [
    "adhesive", "adhesion", '"fell off"', '"came off"', '"peeled"', "peeling", "rash",
    "blister", "blisters", "itch", "itching", "itchy", "irritation", "redness", "allergic",
    "allergy", "skin", "tape", "overpatch",
]
SAMPLE_PER_QUARTER = 25
SAMPLE_SEED = 20261212

# Label taxonomy for narrative classification (one primary label per report).
LABELS = {
    "early_detachment": "Device lifted, loosened or fell off the skin before the intended wear period ended.",
    "skin_irritation": "Redness, itching, rash or irritation at the device site, without blisters or open wounds.",
    "blister_or_wound": "Blisters, open wounds, skin tearing, burns or scarring at the device site.",
    "site_infection": "Infection at the insertion or wear site: cellulitis, abscess, pus, or treatment with antibiotics for the site.",
    "allergic_reaction": "Reaction the report explicitly calls allergic (allergy, contact dermatitis, hives, swelling attributed to allergy).",
    "removal_injury": "Pain or skin damage caused while removing the device or its adhesive.",
    "not_adhesive_related": "The adhesion/skin terms appear but the reported problem is something else (sensor error, needle, software, insertion).",
}

FACTORS = {
    "sweat_or_exercise": "Sweating, exercise, sport or physical activity mentioned.",
    "water": "Swimming, bathing, showering or water exposure mentioned.",
    "heat_or_humidity": "Hot weather, heat or humidity mentioned.",
    "overpatch_or_barrier": "Overpatch, extra tape, barrier film, skin prep or adhesive remover mentioned.",
    "clothing_snag": "Device caught or knocked off by clothing, a doorway, seatbelt or similar.",
}
