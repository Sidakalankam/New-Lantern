from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from typing import Any


MODALITY_ALIASES = {
    "MRI": {"MRI", "MR", "MRA", "MRV"},
    "CT": {"CT", "CTA", "CTV"},
    "US": {"US", "ULTRASOUND", "ECHO", "ECHOCARDIOGRAM", "DOPPLER"},
    "XR": {"XR", "Xray", "X-RAY", "RADIOGRAPH", "CHEST 1 VIEW", "CHEST 2 VIEWS"},
    "MG": {"MG", "MAMMO", "MAMMOGRAPHY", "TOMO"},
    "NM": {"NM", "NUC", "NUCLEAR", "PET", "SPECT", "BONE SCAN"},
    "FL": {"FL", "FLUORO", "FLUOROSCOPY", "ESOPHAGRAM", "SWALLOW", "BARIUM"},
    "IR": {"IR", "ANGIO", "VENOGRAM"},
}


ANATOMY_TERMS = {
    "brain": {"BRAIN", "HEAD", "INTRACRANIAL", "SKULL"},
    "neck": {"NECK", "SOFT TISSUE NECK", "CAROTID", "THYROID", "PARATHYROID"},
    "face": {"FACE", "FACIAL", "MAXILLOFACIAL", "ORBITS", "SINUS", "TEMPORAL BONE", "MANDIBLE"},
    "spine_c": {"CERVICAL", "CERVICL", "C SPINE", "C-SPINE", "CERVICAL SPINE"},
    "spine_t": {"THORACIC", "T SPINE", "T-SPINE", "THORACIC SPINE"},
    "spine_l": {"LUMBAR", "L SPINE", "L-SPINE", "LUMBAR SPINE", "SACRUM", "SI JOINT"},
    "chest": {"CHEST", "THORAX", "LUNG", "PULMONARY", "RIB", "STERNUM"},
    "heart": {"CARDIAC", "HEART", "CORONARY", "MYOCARDIAL", "ECHO", "TTE", "TRANSTHORAC"},
    "breast": {"BREAST", "MAMMO", "MAMMOGRAPHY", "TOMO", "COMBOHD"},
    "abdomen": {"ABDOMEN", "ABD", "LIVER", "GALLBLADDER", "BILIARY", "PANCREAS", "SPLEEN", "KIDNEY", "RENAL"},
    "pelvis": {"PELVIS", "PELVIC", "PROSTATE", "BLADDER", "UTERUS", "OVARY", "HYSTEROSONOGRAM"},
    "hip": {"HIP"},
    "shoulder": {"SHOULDER"},
    "elbow": {"ELBOW"},
    "wrist": {"WRIST"},
    "hand": {"HAND", "FINGER", "THUMB"},
    "knee": {"KNEE"},
    "ankle": {"ANKLE"},
    "foot": {"FOOT", "TOE"},
    "leg": {"FEMUR", "TIBIA", "FIBULA", "LOWER EXTREMITY", "LEG"},
    "arm": {"HUMERUS", "FOREARM", "UPPER EXTREMITY", "ARM"},
    "vascular": {"AORTA", "ARTERIAL", "VENOUS", "VEIN", "DVT", "VASCULAR"},
}


ANATOMY_GROUPS = {
    "neuro": {"brain", "neck", "face"},
    "spine": {"spine_c", "spine_t", "spine_l"},
    "body": {"chest", "heart", "abdomen", "pelvis", "vascular"},
    "upper_ext": {"shoulder", "elbow", "wrist", "hand", "arm"},
    "lower_ext": {"hip", "knee", "ankle", "foot", "leg"},
}


LOW_INFORMATION = {"SCOUT", "LOCALIZER", "GUIDANCE", "BIOPSY", "ASPIRATION", "DRAIN", "TUBE CHECK"}
FOLLOWUP_HINTS = {"STROKE", "MASS", "TUMOR", "CANCER", "NODULE", "ANEURYSM", "FRACTURE", "TRAUMA", "PAIN"}


@dataclass(frozen=True)
class StudyFeatures:
    modality: str
    anatomy: frozenset[str]
    contrast: str
    tokens: frozenset[str]
    description: str
    study_date: date | None


def predict_case(case: dict[str, Any]) -> list[dict[str, Any]]:
    current = extract_features(case.get("current_study", {}))
    predictions = []
    for prior in case.get("prior_studies", []) or []:
        prior_features = extract_features(prior)
        predictions.append(
            {
                "case_id": case.get("case_id"),
                "study_id": prior.get("study_id"),
                "predicted_is_relevant": is_relevant(current, prior_features),
            }
        )
    return predictions


@lru_cache(maxsize=200_000)
def _extract_cached(description: str, study_date: str) -> StudyFeatures:
    normalized = normalize(description)
    tokens = frozenset(re.findall(r"[A-Z0-9]+", normalized))
    return StudyFeatures(
        modality=infer_modality(normalized, tokens),
        anatomy=frozenset(infer_anatomy(normalized)),
        contrast=infer_contrast(normalized),
        tokens=tokens,
        description=normalized,
        study_date=parse_date(study_date),
    )


def extract_features(study: dict[str, Any]) -> StudyFeatures:
    return _extract_cached(str(study.get("study_description") or ""), str(study.get("study_date") or ""))


def is_relevant(current: StudyFeatures, prior: StudyFeatures) -> bool:
    return relevance_score(current, prior) >= 4


def relevance_score(current: StudyFeatures, prior: StudyFeatures) -> int:
    if not current.description or not prior.description:
        return -100
    if contains_any(prior.description, LOW_INFORMATION):
        return -100

    score = 0

    anatomy_overlap = current.anatomy & prior.anatomy
    if anatomy_overlap:
        score += 5
    elif same_anatomy_group(current.anatomy, prior.anatomy):
        score += 2
    else:
        score -= 4

    if current.modality == prior.modality and current.modality != "UNK":
        score += 3
    elif modality_family(current.modality) == modality_family(prior.modality):
        score += 1
    else:
        score -= 1

    if current.contrast == prior.contrast and current.contrast != "unknown":
        score += 1

    token_overlap = content_tokens(current.tokens) & content_tokens(prior.tokens)
    if len(token_overlap) >= 2:
        score += 2
    elif token_overlap:
        score += 1

    if contains_any(current.description, FOLLOWUP_HINTS) and token_overlap:
        score += 1

    # Cross-sectional priors of the same body region often remain useful even
    # when the exact modality differs; plain radiographs generally need a close
    # anatomy match to be worth showing.
    if anatomy_overlap and {current.modality, prior.modality} <= {"CT", "MRI", "NM", "US"}:
        score += 1
    if "XR" in {current.modality, prior.modality} and not anatomy_overlap:
        score -= 2

    months = months_between(current.study_date, prior.study_date)
    if months is not None:
        if months < 0:
            score -= 3
        elif months <= 24:
            score += 1
        elif months > 84 and not anatomy_overlap:
            score -= 1

    return score


def normalize(description: str) -> str:
    text = description.upper()
    text = text.replace("CNTRST", "CONTRAST").replace("W/O", "WITHOUT").replace("W/WO", "WITH WITHOUT")
    text = text.replace("W WO", "WITH WITHOUT").replace("NONCON", "WITHOUT CONTRAST")
    text = re.sub(r"[^A-Z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def infer_modality(description: str, tokens: frozenset[str]) -> str:
    for modality, aliases in MODALITY_ALIASES.items():
        upper_aliases = {alias.upper() for alias in aliases}
        if tokens & {alias for alias in upper_aliases if " " not in alias}:
            return modality
        if any(alias in description for alias in upper_aliases if " " in alias):
            return modality
    if "MAMM" in description:
        return "MG"
    if "COMBOHD" in description or ("SCREENING" in description and "STANDARD" in description):
        return "MG"
    return "UNK"


def infer_anatomy(description: str) -> set[str]:
    anatomy = set()
    padded = f" {description} "
    for label, terms in ANATOMY_TERMS.items():
        for term in terms:
            if f" {term} " in padded:
                anatomy.add(label)
                break

    if "ABDOMEN PELVIS" in description or "ABD PELVIS" in description or "CAP" in description:
        anatomy.update({"abdomen", "pelvis"})
    if "CHEST ABDOMEN PELVIS" in description:
        anatomy.update({"chest", "abdomen", "pelvis"})
    if "HEAD NECK" in description:
        anatomy.update({"brain", "neck"})
    if "BONE SCAN" in description or "TOTAL BODY" in description or "SKULL TO THIGH" in description:
        anatomy.update({"chest", "abdomen", "pelvis", "spine_c", "spine_t", "spine_l"})
    if "BARIUM" in description or "SWALLOW" in description:
        anatomy.update({"neck", "chest"})
    return anatomy


def infer_contrast(description: str) -> str:
    if "WITH WITHOUT CONTRAST" in description or "WITH AND WITHOUT CONTRAST" in description:
        return "with_without"
    if "WITHOUT CONTRAST" in description or "NO CONTRAST" in description:
        return "without"
    if "WITH CONTRAST" in description or "CONTRAST" in description:
        return "with"
    return "unknown"


def same_anatomy_group(left: frozenset[str], right: frozenset[str]) -> bool:
    if left & {"abdomen", "pelvis"} and right & {"abdomen", "pelvis"}:
        return True
    if left & {"chest", "heart"} and right & {"chest", "heart"}:
        return True
    if left & {"vascular"} and right & {"chest", "heart", "abdomen", "pelvis", "vascular"}:
        return True
    return any(
        name != "body" and left & group and right & group
        for name, group in ANATOMY_GROUPS.items()
    )


def modality_family(modality: str) -> str:
    if modality in {"CT", "MRI", "NM"}:
        return "cross_sectional"
    if modality in {"XR", "FL"}:
        return "projection"
    return modality


def content_tokens(tokens: frozenset[str]) -> set[str]:
    stop = {
        "CT",
        "MRI",
        "MR",
        "XR",
        "US",
        "WITH",
        "WITHOUT",
        "AND",
        "CONTRAST",
        "LIMITED",
        "COMPLETE",
        "LEFT",
        "RIGHT",
        "BILATERAL",
        "VIEW",
        "VIEWS",
    }
    return {token for token in tokens if len(token) > 2 and token not in stop}


def contains_any(description: str, terms: set[str]) -> bool:
    return any(term in description for term in terms)


def parse_date(value: str) -> date | None:
    if not value:
        return None
    try:
        return datetime.strptime(value[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def months_between(current: date | None, prior: date | None) -> int | None:
    if current is None or prior is None:
        return None
    return (current.year - prior.year) * 12 + (current.month - prior.month)
