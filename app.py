"""
Google Maps Solo-Owner Leads Scraper.

Uses DataForSEO for Google Maps SERP + reviews and Google Gemini for
owner detection.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
import re
import time
import traceback
import logging
from logging.handlers import RotatingFileHandler

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from dataforseo_client import DataForSeoError, ReviewRequest, fetch_reviews_batch, maps_search

# Eagerly import google-genai so threaded workers don't race on lazy imports.
# Use importlib to avoid namespace-package resolution issues with "from google import genai"
# which can fail under Streamlit's re-execution model.
try:
    import importlib as _importlib
    _genai_module = _importlib.import_module("google.genai")
    _genai_types = _importlib.import_module("google.genai.types")
    print("[STARTUP] google-genai loaded OK", flush=True)
except Exception as _genai_err:
    _genai_module = None  # type: ignore[assignment]
    _genai_types = None  # type: ignore[assignment]
    print(f"[STARTUP] google-genai import FAILED: {type(_genai_err).__name__}: {_genai_err}", flush=True)

try:
    from streamlit_extras.metric_cards import style_metric_cards
except Exception:
    def style_metric_cards():
        pass

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
NICHES = [
    "plumber",
    "HVAC",
    "electrician",
    "locksmith",
    "garage door",
    "mobile detailer",
    "power washer",
    "floorer",
    "roofer",
    "dentist",
    "chiropractor",
]
MIN_CONFIDENCE = 0.7
MAX_REVIEWS_TO_ANALYZE = 20
MIN_REVIEWS = 2
MAX_REVIEWS = 120
CACHE_MAX_AGE_SECONDS = 7 * 24 * 60 * 60
CACHE_SCHEMA_VERSION = 4
OWNER_WORKERS = 8
EARLY_STOP_REVIEW_SNIPPETS = 8
LISTING_WORKERS = 4
LISTING_TIMEOUT_SECONDS = 15
REVIEW_SCROLL_CYCLES = 6

# Prefer in-session scraping (more reliable + lower CPU) over spinning up parallel worker browsers.
USE_WORKER_BROWSERS = False
TRAINING_MODEL_FILE = "review_trainer_model.json"

# ---------------------------------------------------------------------------
# Logging (debug-focused, file-based)
# ---------------------------------------------------------------------------
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
try:
    os.makedirs(LOG_DIR, exist_ok=True)
except Exception:
    # If we cannot create the directory, fall back to current working directory.
    LOG_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(LOG_DIR, "app.log")


def _init_root_logger() -> logging.Logger:
    logger = logging.getLogger("solo_app")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    try:
        file_handler = RotatingFileHandler(
            LOG_FILE,
            maxBytes=2_000_000,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    except Exception:
        # If file handler fails (e.g. permission issues), at least keep console logging.
        pass

    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)
    console.setFormatter(fmt)
    logger.addHandler(console)
    return logger


_ROOT_LOGGER = _init_root_logger()


def get_logger(component: str = "app") -> logging.Logger:
    """Return a component-specific logger (e.g. 'solo_app.scrape')."""
    return _ROOT_LOGGER.getChild(component)


def log_event(component: str, level: int, message: str, **fields) -> None:
    """Structured-ish logging helper for debugging.

    Example:
        log_event("scrape", logging.INFO, "scrape_start", city=city, niche=niche)
    """
    logger = get_logger(component)
    if fields:
        try:
            payload = json.dumps(fields, ensure_ascii=False, sort_keys=True)
            logger.log(level, "%s %s", message, payload)
        except Exception:
            logger.log(level, "%s %s", message, fields)
    else:
        logger.log(level, "%s", message)


def is_qualified_lead_row(row: dict) -> bool:
    owner = str(row.get("owner_name") or "").strip().lower()
    conf = float(row.get("confidence_score") or 0)
    return bool(row.get("solo")) and conf >= MIN_CONFIDENCE and owner not in ("", "unknown", "none", "null")


_STOP_WORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "have", "were",
    "was", "are", "has", "had", "been", "but", "they", "them", "then",
    "than", "when", "what", "which", "who", "how", "can", "will", "just",
    "also", "very", "really", "about", "into", "our", "your", "you",
    "its", "there", "their", "she", "her", "his", "him", "too",
    # Domain/niche noise words that don't help detect solo ownership
    "plumbing", "plumber", "pipe", "drain", "water", "heater", "sewer",
    "cleaning", "clean", "cleaner", "washing", "wash", "pressure", "power",
    "detailing", "detail", "car", "auto", "mobile", "ceramic", "coating",
    "flooring", "floor", "carpet", "tile", "wood", "hardwood",
    "roofing", "roof", "roofer", "hvac", "ac", "heating", "cooling",
    "service", "services", "company", "business", "job", "work", "worker", "workers",
    "house", "home", "building", "property", "project", 
    "good", "great", "awesome", "excellent", "amazing", "best", "recommend", "highly",
    "time", "price", "cost", "quality", "responsive", "professional", "punctual", "value",
    "call", "called", "came", "fix", "fixed", "repair", "repaired", "install", "installed",
    "day", "days", "week", "weeks", "month", "months", "year", "years", "today", "tomorrow"
})
_NEGATION_CUES = frozenset({
    "not", "no", "never", "don't", "doesn't", "didn't", "isn't", "aren't",
    "wasn't", "weren't", "won't", "can't", "couldn't", "wouldn't",
    "shouldn't", "nor", "neither", "nobody", "nothing",
})


def _tokenize_for_training(text: str) -> list[str]:
    if not text:
        return []
    raw = re.findall(r"[a-z0-9']+", text.lower())
    tokens: list[str] = []
    negate_window = 0
    for w in raw:
        if w in _NEGATION_CUES:
            negate_window = 2
            continue
        if len(w) < 3 or w in _STOP_WORDS:
            continue
        if negate_window > 0:
            tokens.append(f"NOT_{w}")
            negate_window -= 1
        else:
            tokens.append(w)
    bigrams = [f"{tokens[j]}_{tokens[j+1]}" for j in range(len(tokens) - 1)]
    return tokens + bigrams


def _clean_trainer_review_text(text: str) -> str:
    """Safely remove Google Topics widget text and obvious owner replies from review text."""
    if not text:
        return ""
    # Remove owner reply blocks entirely if it starts with one
    if re.search(r"^(?:Dear|Hi|Hello)\s+[A-Za-z]+,\s*(?:Thank|We|I)", text[:60], re.IGNORECASE) or \
       re.search(r"^(?:Thank you|Thanks)(?:\s+so much)?\s+(?:for|for taking)", text[:60], re.IGNORECASE):
        return ""
    
    # Strip known widget texts from the end
    text = re.sub(r"\bresponse\s+from\s+the\s+owner\b[\s\S]*$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*(?:Price|Service|Quality)\s+assessment\b[\s\S]*$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\bServices\s+(?:Power|Drain|Plumbing|Sewer|Auto|Car|Flooring|Service not listed|Water heater)\b[\s\S]*$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:Positive|Negative)\s+(?:Responsiveness|Punctuality|Quality|Professionalism|Value)\b[\s\S]*$", "", text, flags=re.IGNORECASE)
    return text.strip()


def _extract_meta_features(text: str) -> list[str]:
    """Extract meta-features that predict: 'If I call this business, will I
    reach an owner / decision-maker?'  Not just 'is it solo-owned'."""
    feats: list[str] = []
    low = (text or "").lower()

    # ── Owner / personal signals ──────────────────────────────────────
    if re.search(r"\bowner\b", low):
        feats.append("_META_OWNER")
    if re.search(r"\b(himself|herself|personally|hands[- ]on|owner[- ]operated|owner[- ]run)\b", low):
        feats.append("_META_PERSONAL")
    if re.search(r"\b(family|husband|wife|son|daughter|brother|sister|mom|dad)\b", low):
        feats.append("_META_FAMILY")

    # ── Team language — split mild vs heavy ───────────────────────────
    team_hits = len(re.findall(r"\b(team|staff|crew|employees|workers)\b", low))
    if team_hits >= 3:
        feats.append("_META_TEAM_HEAVY")
    elif team_hits >= 1:
        feats.append("_META_TEAM_MILD")

    # ── Hard-NO signals (rotating staff, no single contact) ──────────
    if re.search(r"\b(different|rotating|various|multiple|another|several)\s+(technician|techs?|person|people|staff|crew|employees?|workers?|guys?|plumbers?|electricians?|cleaners?|painters?)\b", low):
        feats.append("_META_ROTATING")

    if re.search(r"\bsent\s+(a\s+)?(tech|technician|guy|someone)\b", low):
        feats.append("_META_DISPATCH_LANGUAGE")

    # ── Pronoun signals ────────────────────────────────────────────────
    he_count = len(re.findall(r"\b(he|his|him)\b", low))
    she_count = len(re.findall(r"\b(she|her|hers)\b", low))
    they_count = len(re.findall(r"\b(they|their|them)\b", low))
    if he_count > 0 and he_count > they_count * 2:
        feats.append("_META_HE_DOMINANT")
    if she_count > 0 and she_count > they_count * 2:
        feats.append("_META_SHE_DOMINANT")

    # ── Name-based features ──────────────────────────────────────────
    _NAME_STOP = frozenset({
        "The", "And", "This", "They", "He", "She", "It", "We", "I", "A",
        "In", "On", "At", "To", "For", "With", "Thank", "Thanks", "Great",
        "Good", "Very", "Awesome", "Excellent", "Highly", "Recommend", "Our",
        "My", "Your", "When", "If", "Just", "So", "Then", "As", "But",
        "Job", "Work", "Service", "Price", "Quality", "Professional",
        "Punctual", "Responsive", "Value", "Positive", "Negative", "Services",
        "Assessment", "Owner", "Team", "Staff", "Crew", "Guys", "Not", "No",
        "Yes", "Was", "Were", "Did", "Had", "Has", "Have", "Are", "Is",
        "Can", "Could", "Would", "Should", "Will", "Like", "Love", "Best",
        "Always", "Never", "Day", "Week", "Month", "Year", "Today",
        "Tomorrow", "After", "Before", "Called", "Came", "Made", "Got",
    })
    names_found = re.findall(r"\b[A-Z][a-z]{2,15}\b", text or "")
    valid_names = [n for n in names_found if n not in _NAME_STOP and n.lower() not in _STOP_WORDS]
    name_counts: dict[str, int] = {}
    for n in valid_names:
        name_counts[n] = name_counts.get(n, 0) + 1

    if name_counts:
        sorted_names = sorted(name_counts.items(), key=lambda kv: -kv[1])
        max_name = sorted_names[0][0]
        max_count = sorted_names[0][1]
        second_count = sorted_names[1][1] if len(sorted_names) >= 2 else 0

        # One name mentioned 3+ times
        if max_count >= 3:
            feats.append("_META_SINGLE_NAME_REPEATED")
        # One dominant name (≥2 mentions and 2× any other name)
        if max_count >= 2 and (second_count == 0 or max_count >= second_count * 2):
            feats.append("_META_DOMINANT_NAME")
        # ★ NEW: Very dominant name (5+ mentions, 3× any other)
        if max_count >= 5 and (second_count == 0 or max_count >= second_count * 3):
            feats.append("_META_NAME_VERY_DOMINANT")

    # ── Advanced structural features ─────────────────────────────────
    if re.search(r"\b(i|my|we)\b.{1,30}\b(owner|manager|boss)\b", low) or \
       re.search(r"\b(owner|manager|boss)\b.{1,30}\b(i|my|we)\b", low):
        feats.append("_META_FIRST_PERSON_QUOTE")

    if re.search(r"\bfamily\s+(owned|run|business)\b", low):
        feats.append("_META_FAMILY_BUSINESS_EXPLICIT")

    if re.search(r"\b(husband\s+and\s+wife|one\s+man\s+show|guy\s+and\s+his\s+(wife|son)|mom\s+and\s+pop)\b", low):
        feats.append("_META_HUSBAND_WIFE")

    if re.search(r"\b(owner\s+operated|did\s+the\s+work\s+himself|came\s+out\s+himself|runs\s+it\s+himself)\b", low):
        feats.append("_META_OWNER_OPERATED_EXPLICIT")

    # Owner-does-work: "owner" near an action verb
    if re.search(
        r"\bowner\b.{0,20}\b(came|fixed|installed|cleaned|did|does|handled|"
        r"arrived|showed|quoted|repaired|replaced|completed|answered|responded)\b",
        low,
    ) or re.search(
        r"\b(came|fixed|installed|cleaned|did|does|handled|arrived|showed|"
        r"quoted|repaired|replaced|completed|answered|responded)\b.{0,20}\bowner\b",
        low,
    ):
        feats.append("_META_OWNER_DOES_WORK")

    # "One man" / "one person" / "does everything himself"
    if re.search(r"\b(one\s+man|one\s+person|one\s+guy|does\s+everything|runs\s+it\s+(all\s+)?by\s+himself)\b", low):
        feats.append("_META_ONE_PERSON_EXPLICIT")

    # ── ★ NEW: Owner-reachability features ───────────────────────────

    # "Ask for NAME" / "request NAME" / "call NAME"
    _NON_NAME_CAPS = frozenset({
        "The", "They", "Their", "He", "She", "It", "We", "You", "Who",
        "What", "How", "My", "Our", "This", "That", "These", "Those",
        "There", "Then", "When", "Where", "And", "But", "For", "With",
    })
    if re.search(
        r"\b(?:ask\s+for|request|call|ask\s+about)\s+([A-Z][a-z]{2,23})\b",
        text or "",
    ):
        m = re.search(r"\b(?:ask\s+for|request|call|ask\s+about)\s+([A-Z][a-z]{2,23})\b", text or "")
        if m and m.group(1) not in _NON_NAME_CAPS:
            feats.append("_META_ASK_FOR_NAME")

    # "Owner/manager/president/founder NAME" or "NAME the owner/manager"
    if re.search(r"\b(?:owner|manager|president|founder)\s+[A-Z][a-z]{2,23}\b", text or "") or \
       re.search(r"\b[A-Z][a-z]{2,23}.{0,10}\b(?:the\s+owner|the\s+manager|the\s+founder)\b", text or ""):
        feats.append("_META_OWNER_TITLE")

    # NAME + action verb appearing in 3+ separate review-like contexts
    _ACTION_VERBS_RE = (
        r"(?:came\s+(?:out|to|and|over)|arrived|showed\s+up|fixed|installed|"
        r"quoted|repaired|cleaned|completed|handled|explained|helped|"
        r"replaced|inspected|responded|did|does|was\s+(?:great|awesome|amazing|fantastic|professional))"
    )
    name_action_hits: dict[str, int] = {}
    for m in re.finditer(
        rf"\b([A-Z][a-z]{{2,23}})\s+{_ACTION_VERBS_RE}\b", text or ""
    ):
        n = m.group(1)
        if n not in _NON_NAME_CAPS and n not in _NAME_STOP:
            name_action_hits[n] = name_action_hits.get(n, 0) + 1
    if any(c >= 3 for c in name_action_hits.values()):
        feats.append("_META_NAME_PLUS_ACTION")

    # General person-name-in-context signal (kept from original)
    def _has_person_name_signal(t: str) -> bool:
        if re.search(
            r"\b(?:ask(?:ed)?\s+for|worked\s+with|spoke\s+with|talked\s+to|"
            r"met\s+with|thanks\s+to)\s+[A-Z][a-z]{2,23}\b", t,
        ):
            return True
        for m in re.finditer(
            rf"\b([A-Z][a-z]{{2,23}})\s+{_ACTION_VERBS_RE}\b", t,
        ):
            if m.group(1) not in _NON_NAME_CAPS:
                return True
        return False
    if _has_person_name_signal(text or ""):
        feats.append("_META_PERSON_NAME")

    # ── ★ Interaction features (capture combinations) ────────────────
    has_name = "_META_SINGLE_NAME_REPEATED" in feats or "_META_DOMINANT_NAME" in feats
    has_team = "_META_TEAM_MILD" in feats or "_META_TEAM_HEAVY" in feats

    # Name + team = "has employees but identifiable owner" → still call
    if has_name and has_team:
        feats.append("_META_NAME_DESPITE_TEAM")

    # Strong name signal without any he/she pronoun dominance
    # (catches cases like "Cynthia" where reviewers use "they" generically)
    has_pronoun_signal = "_META_HE_DOMINANT" in feats or "_META_SHE_DOMINANT" in feats
    if has_name and not has_pronoun_signal:
        feats.append("_META_NAME_NO_PRONOUN")

    # "she/her" used significantly (any she_count > 2) = female owner signal
    if she_count >= 3:
        feats.append("_META_SHE_PRESENT")

    return feats


def _trainer_model_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), TRAINING_MODEL_FILE)


_TRAINER_FEATURE_NAMES: list[str] = [
    # Binary meta-features
    "_META_OWNER", "_META_PERSONAL", "_META_FAMILY",
    "_META_TEAM_MILD", "_META_TEAM_HEAVY",
    "_META_ROTATING", "_META_DISPATCH_LANGUAGE",
    "_META_HE_DOMINANT", "_META_SHE_DOMINANT",
    "_META_SINGLE_NAME_REPEATED", "_META_DOMINANT_NAME", "_META_NAME_VERY_DOMINANT",
    "_META_FIRST_PERSON_QUOTE",
    "_META_FAMILY_BUSINESS_EXPLICIT", "_META_HUSBAND_WIFE",
    "_META_OWNER_OPERATED_EXPLICIT", "_META_OWNER_DOES_WORK",
    "_META_ONE_PERSON_EXPLICIT",
    "_META_ASK_FOR_NAME", "_META_OWNER_TITLE",
    "_META_NAME_PLUS_ACTION", "_META_PERSON_NAME",
    # Interaction features
    "_META_NAME_DESPITE_TEAM", "_META_NAME_NO_PRONOUN", "_META_SHE_PRESENT",
    # Numeric features (continuous)
    "_NUM_TOP_NAME_COUNT",       # how many times the most-mentioned name appears
    "_NUM_NAME_DOMINANCE_RATIO", # top_name_count / second_name_count (0 if only 1 name)
    "_NUM_HE_COUNT",             # raw "he/his/him" count
    "_NUM_THEY_COUNT",           # raw "they/their/them" count
    "_NUM_HE_THEY_RATIO",        # he_count / (they_count + 1)
    "_NUM_TEAM_MENTIONS",        # count of team/staff/crew/employees/workers
    "_NUM_UNIQUE_NAMES",         # how many distinct person names found
    "_NUM_NAME_ACTION_HITS",     # how many NAME+action_verb matches
    "_NUM_OWNER_MENTIONS",       # how many times "owner" appears
    "_NUM_SHE_COUNT",            # raw "she/her/hers" count
    "_NUM_PERSONAL_PRONOUN_RATIO",  # (he + she) / (they + 1)
    "_NUM_TOP_NAME_RATIO",       # top_name_count / unique_names (how much does top name stand out?)
    "_NUM_ACTION_PER_NAME",      # action_hits / top_name_count (names in context vs just mentioned)
    "_NUM_REACHABILITY",         # composite reachability score
    # Per-review analysis features
    "_PRV_REVIEWS_WITH_NAME",    # how many reviews mention a person name
    "_PRV_REVIEWS_WITH_HE_SHE",  # how many reviews use he/she/her/him
    "_PRV_REVIEWS_WITH_THEY",    # how many reviews use they/their/them
    "_PRV_PCT_NAME",             # % of reviews with a person name
    "_PRV_PCT_HE_SHE",           # % of reviews with he/she
    "_PRV_PCT_THEY",             # % of reviews with they/their
    "_PRV_NAME_CONSISTENCY",     # max(reviews mentioning same name) / total reviews
    "_PRV_TOTAL_REVIEWS",        # total review count
]


def _extract_numeric_features(text: str) -> dict[str, float]:
    """Extract continuous numeric features from review text."""
    low = (text or "").lower()
    nums: dict[str, float] = {}

    # Name analysis
    _NAME_STOP = frozenset({
        "The", "And", "This", "They", "He", "She", "It", "We", "I", "A",
        "In", "On", "At", "To", "For", "With", "Thank", "Thanks", "Great",
        "Good", "Very", "Awesome", "Excellent", "Highly", "Recommend", "Our",
        "My", "Your", "When", "If", "Just", "So", "Then", "As", "But",
        "Job", "Work", "Service", "Price", "Quality", "Professional",
        "Punctual", "Responsive", "Value", "Positive", "Negative", "Services",
        "Assessment", "Owner", "Team", "Staff", "Crew", "Guys", "Not", "No",
        "Yes", "Was", "Were", "Did", "Had", "Has", "Have", "Are", "Is",
        "Can", "Could", "Would", "Should", "Will", "Like", "Love", "Best",
        "Always", "Never", "Day", "Week", "Month", "Year", "Today",
        "Tomorrow", "After", "Before", "Called", "Came", "Made", "Got",
    })
    names_found = re.findall(r"\b[A-Z][a-z]{2,15}\b", text or "")
    valid_names = [n for n in names_found if n not in _NAME_STOP and n.lower() not in _STOP_WORDS]
    name_counts: dict[str, int] = {}
    for n in valid_names:
        name_counts[n] = name_counts.get(n, 0) + 1

    if name_counts:
        sorted_counts = sorted(name_counts.values(), reverse=True)
        nums["_NUM_TOP_NAME_COUNT"] = float(sorted_counts[0])
        if len(sorted_counts) >= 2 and sorted_counts[1] > 0:
            nums["_NUM_NAME_DOMINANCE_RATIO"] = sorted_counts[0] / sorted_counts[1]
        else:
            nums["_NUM_NAME_DOMINANCE_RATIO"] = float(sorted_counts[0])  # infinite dominance
        nums["_NUM_UNIQUE_NAMES"] = float(len(name_counts))
    else:
        nums["_NUM_TOP_NAME_COUNT"] = 0.0
        nums["_NUM_NAME_DOMINANCE_RATIO"] = 0.0
        nums["_NUM_UNIQUE_NAMES"] = 0.0

    # Pronoun counts
    he_count = len(re.findall(r"\b(he|his|him)\b", low))
    she_count = len(re.findall(r"\b(she|her|hers)\b", low))
    they_count = len(re.findall(r"\b(they|their|them)\b", low))
    nums["_NUM_HE_COUNT"] = float(he_count)
    nums["_NUM_SHE_COUNT"] = float(she_count)
    nums["_NUM_THEY_COUNT"] = float(they_count)
    nums["_NUM_HE_THEY_RATIO"] = he_count / (they_count + 1.0)
    nums["_NUM_PERSONAL_PRONOUN_RATIO"] = (he_count + she_count) / (they_count + 1.0)

    # Team mentions
    nums["_NUM_TEAM_MENTIONS"] = float(len(re.findall(r"\b(team|staff|crew|employees|workers)\b", low)))

    # Name + action verb hits
    _ACTION_VERBS_RE = (
        r"(?:came\s+(?:out|to|and|over)|arrived|showed\s+up|fixed|installed|"
        r"quoted|repaired|cleaned|completed|handled|explained|helped|"
        r"replaced|inspected|responded|did|does|was\s+(?:great|awesome|amazing|fantastic|professional))"
    )
    _NON_NAME_CAPS = frozenset({
        "The", "They", "Their", "He", "She", "It", "We", "You", "Who",
        "What", "How", "My", "Our", "This", "That", "These", "Those",
        "There", "Then", "When", "Where", "And", "But", "For", "With",
    })
    action_hits = 0
    for m in re.finditer(rf"\b([A-Z][a-z]{{2,23}})\s+{_ACTION_VERBS_RE}\b", text or ""):
        if m.group(1) not in _NON_NAME_CAPS and m.group(1) not in _NAME_STOP:
            action_hits += 1
    nums["_NUM_NAME_ACTION_HITS"] = float(action_hits)

    # Owner mentions
    nums["_NUM_OWNER_MENTIONS"] = float(len(re.findall(r"\bowner\b", low)))

    # Name-to-unique-names ratio: how dominant is the top name relative to total names?
    # High ratio = one person stands out. Low ratio = many equal names (corporate).
    if nums["_NUM_UNIQUE_NAMES"] > 0:
        nums["_NUM_TOP_NAME_RATIO"] = nums["_NUM_TOP_NAME_COUNT"] / nums["_NUM_UNIQUE_NAMES"]
    else:
        nums["_NUM_TOP_NAME_RATIO"] = 0.0

    # Action-hits-to-name ratio: are names appearing in ACTION context or just mentioned?
    if nums["_NUM_TOP_NAME_COUNT"] > 0:
        nums["_NUM_ACTION_PER_NAME"] = nums["_NUM_NAME_ACTION_HITS"] / nums["_NUM_TOP_NAME_COUNT"]
    else:
        nums["_NUM_ACTION_PER_NAME"] = 0.0

    # Composite reachability signal: combines he-dominance with name presence
    # Higher = more likely to reach a specific person
    nums["_NUM_REACHABILITY"] = (
        nums["_NUM_PERSONAL_PRONOUN_RATIO"] * 2.0
        + nums["_NUM_TOP_NAME_RATIO"] * 3.0
        + nums["_NUM_NAME_ACTION_HITS"] * 0.5
        + nums["_NUM_OWNER_MENTIONS"] * 1.0
    )

    return nums


def _meta_features_to_vector(feats: list[str], numeric_feats: dict[str, float] | None = None) -> list[float]:
    feat_set = set(feats)
    vec: list[float] = []
    for f in _TRAINER_FEATURE_NAMES:
        if f.startswith("_NUM_"):
            vec.append(float((numeric_feats or {}).get(f, 0.0)))
        else:
            vec.append(1.0 if f in feat_set else 0.0)
    return vec


def load_review_preference_model(model_path: str | None = None) -> dict | None:
    path = model_path or _trainer_model_path()
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            model = json.load(f)
        if not isinstance(model, dict) or not isinstance(model.get("token_log_odds"), dict):
            return None
        return model
    except Exception:
        return None


def score_would_call_probability(reviews_text: str, business_name: str = "", model_path: str | None = None) -> float | None:
    model = load_review_preference_model(model_path=model_path)
    if not model:
        return None

    # v5+: use sklearn model
    if model.get("model_type") == "gradient_boosting":
        import joblib
        sklearn_path = model.get("sklearn_model_path") or (model_path or _trainer_model_path()).replace(".json", ".joblib")
        if not os.path.exists(sklearn_path):
            return None
        data = joblib.load(sklearn_path)
        clf = data["clf"]
        feats = _extract_meta_features(reviews_text)
        nums = _extract_numeric_features(reviews_text)
        vec = _meta_features_to_vector(feats, nums)
        proba = clf.predict_proba([vec])[0][1]
        return _clamp_probability(float(proba))

    # v4 fallback: old Naive Bayes
    token_log_odds = model.get("token_log_odds") or {}
    logit = float(model.get("prior_log_odds") or 0.0)
    _n_labels = int(model.get("n_raw_labels", 0))
    if _n_labels >= 1000:
        toks = set(_tokenize_for_training(reviews_text))
        toks.update(_extract_meta_features(reviews_text))
    else:
        toks = set(_extract_meta_features(reviews_text))
    if not toks:
        return None
    for t in toks:
        if t in token_log_odds:
            logit += float(token_log_odds[t])
    logit = max(-20.0, min(20.0, logit))
    return _clamp_probability(1.0 / (1.0 + math.exp(-logit)))


def _clamp_probability(value: float, lo: float = 0.05, hi: float = 0.95) -> float:
    return max(lo, min(hi, float(value)))


PERSON_NAME_BLOCKLIST = {
    "accept", "all", "am", "and", "book", "business", "call", "closed", "crew",
    "directions", "great", "help", "hours", "manager", "more", "my", "new",
    "not", "office", "open", "owner", "plumber", "professional", "rating", "rep",
    "repair", "results", "roof", "roofing", "sales", "schedule", "service",
    "staff", "suite", "team", "technician", "thank", "thanks", "website", "yes",
}
COMPANY_WORD_BLOCKLIST = {
    "and", "co", "company", "construction", "contracting", "contractor", "exteriors",
    "gutters", "home", "inc", "llc", "ltd", "pros", "repair", "replacement",
    "rescue", "restoration", "roof", "roofers", "roofing", "services", "solutions",
    "sons", "systems", "the", "works",
}
PERSON_CONTEXT_VERBS = (
    "answered", "arrived", "came", "cleaned", "communicated", "completed",
    "coordinated", "delivered", "did", "explained", "fixed", "handled", "helped",
    "installed", "inspected", "made", "quoted", "repaired", "replaced",
    "responded", "scheduled", "showed", "walked", "was", "were",
)

def normalize_person_name(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = re.sub(r"[^A-Za-z' -]", " ", str(value)).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return None
    parts = []
    for raw_part in cleaned.split():
        part = raw_part.strip("' -")
        if not part:
            continue
        if len(part) < 2 or len(part) > 24:
            return None
        lowered = part.lower()
        if lowered in PERSON_NAME_BLOCKLIST:
            return None
        parts.append(part.capitalize())
    if not parts:
        return None
    return " ".join(parts[:2])


def extract_contextual_person_names(reviews_text: str) -> dict[str, int]:
    if not reviews_text:
        return {}

    counts: dict[str, int] = {}
    patterns = [
        r"\b([A-Z][a-z]{1,23})\s+and\s+([A-Z][a-z]{1,23})\b",
        r"\b([A-Z][a-z]{1,23})\s+and\s+(?:his|her)\s+team\b",
        r"\b([A-Z][a-z]{1,23})\s+and\s+team\b",
        r"\b(?i:ask for|asked for|worked with|spoke with|talked to|met with|contacted|called|dealt with|thanks to|thank you)\s+([A-Z][a-z]{1,23})\b",
        r"\b(?i:owner|owners?|manager|project manager|sales rep|representative|technician)\s+(?i:named\s+)?([A-Z][a-z]{1,23})\b",
        rf"\b([A-Z][a-z]{{1,23}})\s+(?:{'|'.join(PERSON_CONTEXT_VERBS)})\b",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, reviews_text):
            for group in match.groups():
                name = normalize_person_name(group)
                if not name:
                    continue
                counts[name] = counts.get(name, 0) + 1
    return counts


def extract_owner_name_from_replies(owner_answers: list[str]) -> str | None:
    """Extract owner's first name from reply signatures.

    Owner replies on Google Maps often end with a signature like:
    "Thank you! - Mike", "Best, Sarah", "Mike, Owner"
    or start with "Hi, this is Mike from..."
    """
    if not owner_answers:
        return None
    from collections import Counter
    name_counts: Counter = Counter()

    for reply in owner_answers:
        reply = reply.strip()
        if not reply:
            continue
        # Common sign-off patterns:
        # "Thank you! - Mike"  /  "Best regards, Sarah"  /  "- Mike"
        # "Cheers, Mike"  /  "Thanks, Mike Owner"
        sign_off = re.search(
            r"(?:^|\n)\s*[-–—]\s*([A-Z][a-z]{1,20})\s*[,.]?\s*(?:Owner|Manager|Founder|President|CEO|Operations)?\s*$",
            reply,
        )
        if sign_off:
            name = normalize_person_name(sign_off.group(1))
            if name:
                name_counts[name] += 1
                continue

        # "Best, Mike" / "Cheers, Mike" / "Thanks, Mike" / "Sincerely, Mike"
        sign_off2 = re.search(
            r"\b(?:best|cheers|thanks|sincerely|regards|warm regards|thank you|many thanks)[,!.]?\s+[-–—]?\s*([A-Z][a-z]{1,20})\s*[,.]?\s*(?:Owner|Manager|Founder)?\s*$",
            reply,
            re.IGNORECASE,
        )
        if sign_off2:
            name = normalize_person_name(sign_off2.group(1))
            if name:
                name_counts[name] += 1
                continue

        # "Hi, this is Mike from..." / "Hello, my name is Mike"
        intro = re.search(
            r"\b(?:this is|my name is|i'm|i am)\s+([A-Z][a-z]{1,20})\b",
            reply,
            re.IGNORECASE,
        )
        if intro:
            name = normalize_person_name(intro.group(1))
            if name:
                name_counts[name] += 1
                continue

        # "Mike here" at the start of a reply
        mike_here = re.match(r"^([A-Z][a-z]{1,20})\s+here\b", reply)
        if mike_here:
            name = normalize_person_name(mike_here.group(1))
            if name:
                name_counts[name] += 1

    if not name_counts:
        return None

    # Return the most frequently appearing name
    best_name, best_count = name_counts.most_common(1)[0]
    if best_count >= 1:
        return best_name
    return None


def has_owner_signals(reviews_text: str) -> bool:
    text = (reviews_text or "").strip()
    if len(text) < 40:
        return False
    # Fast deterministic signal: any contextual person names extracted?
    try:
        return len(extract_contextual_person_names(text)) > 0
    except Exception:
        return False


def closes_between_5_and_6_local(work_hours: dict | None) -> bool:
    """
    Returns True if any weekday (Mon–Fri) has a closing time around 5–6pm local.

    Uses DataForSEO `work_hours.timetable` structure:
      { "timetable": { "monday": [ { "open": {hour,minute}, "close": {hour,minute} }, ... ], ... } }
    """
    if not work_hours:
        return False
    timetable = work_hours.get("timetable") or {}
    weekdays = ("monday", "tuesday", "wednesday", "thursday", "friday")
    for day in weekdays:
        slots = timetable.get(day) or []
        for slot in slots:
            close = slot.get("close") or {}
            try:
                h = int(close.get("hour"))
            except Exception:
                continue
            # Treat 17:00–18:59 as acceptable “5–6pm” closing.
            if h in (17, 18):
                return True
    return False


def count_name_mentions(reviews_text: str, owner_name: str | None) -> int:
    if not reviews_text or not owner_name:
        return 0
    review_text_lower = reviews_text.lower()
    tokens = [t.lower() for t in owner_name.split() if t.strip()]
    candidates = set()
    if tokens:
        candidates.add(" ".join(tokens))
        candidates.add(tokens[0])
    mention_count = 0
    for cand in candidates:
        try:
            hits = len(re.findall(rf"\b{re.escape(cand)}\b", review_text_lower))
            mention_count = max(mention_count, hits)
        except Exception:
            continue
    return mention_count


def owner_has_person_context(reviews_text: str, owner_name: str | None) -> bool:
    normalized = normalize_person_name(owner_name)
    if not normalized:
        return False
    first = re.escape(normalized.split()[0])
    patterns = [
        rf"\b(?i:ask for|asked for|worked with|spoke with|talked to|met with|contacted|called|dealt with|thanks to|thank you)\s+{first}\b",
        rf"\b(?i:owner|owners?|manager|project manager|sales rep|representative|technician)\s+(?i:named\s+)?{first}\b",
        rf"\b{first}\b\s+(?:{'|'.join(PERSON_CONTEXT_VERBS)})\b",
        rf"\b{first}\b\s+and\s+[A-Z][a-z]{{1,23}}\b",
        rf"\b[A-Z][a-z]{{1,23}}\b\s+and\s+\b{first}\b",
        rf"\b{first}\b\s+and\s+(?:his|her)\s+team\b",
        rf"\b{first}\b\s+and\s+team\b",
    ]
    return any(re.search(pattern, reviews_text) for pattern in patterns)


def owner_is_paired_with_other_name(reviews_text: str, owner_name: str | None, other_names: list[str]) -> bool:
    normalized = normalize_person_name(owner_name)
    if not normalized or not other_names:
        return False
    first = re.escape(normalized.split()[0])
    for other_name in other_names:
        other_first = re.escape(other_name.split()[0])
        if re.search(rf"\b{first}\b\s+and\s+\b{other_first}\b", reviews_text):
            return True
        if re.search(rf"\b{other_first}\b\s+and\s+\b{first}\b", reviews_text):
            return True
    return False


def owner_name_matches_business_name(owner_name: str | None, business_name: str | None) -> bool:
    normalized_owner = normalize_person_name(owner_name)
    if not normalized_owner or not business_name:
        return False
    owner_tokens = {part.lower() for part in normalized_owner.split()}
    business_tokens = {
        token.lower()
        for token in re.findall(r"[A-Za-z']+", business_name)
        if token and token.lower() not in COMPANY_WORD_BLOCKLIST
    }
    return bool(owner_tokens & business_tokens)


def validate_owner_detection(reviews_text: str, business_name: str, detected: dict) -> dict:
    owner_name = normalize_person_name(detected.get("owner_name"))
    solo = bool(detected.get("solo", False))
    confidence = float(detected.get("confidence", 0) or 0)
    reason = str(detected.get("reason", "") or "")[:200]
    review_lower = (reviews_text or "").lower()

    def extract_simple_first_names(text: str) -> set[str]:
        # Broad first-name-ish extraction for disqualifying obvious multi-staff cases.
        # Keep conservative: only used as a guardrail, not as a positive owner signal.
        if not text:
            return set()
        stop = {
            "i", "we", "our", "the", "a", "an", "and", "or", "to", "of", "in", "on", "for",
            "dr", "mr", "mrs", "ms",
        }
        out: set[str] = set()
        for token in re.findall(r"\b[A-Z][a-z]{1,23}\b", text):
            name = normalize_person_name(token)
            if not name:
                continue
            first = name.split()[0].lower()
            if first in stop:
                continue
            out.add(name.split()[0])
        return out

    # Hard negative signal: the reviewer explicitly says it's different people/techs.
    rotation_phrases = (
        "different person",
        "different people",
        "different technician",
        "different tech",
        "almost every time",
        "every time we call",
        "various technicians",
        "multiple technicians",
    )
    if any(p in review_lower for p in rotation_phrases):
        names_seen = extract_simple_first_names(reviews_text)
        if len(names_seen) >= 2:
            solo = False
            confidence = min(confidence, 0.35)
            reason = (reason + " | Review implies multiple rotating staff; not an owner-run shop").strip(" |")

    if owner_name:
        mention_count = count_name_mentions(reviews_text, owner_name)
        contextual_names = extract_contextual_person_names(reviews_text)
        owner_context = contextual_names.get(owner_name, 0)
        if not owner_context and owner_has_person_context(reviews_text, owner_name):
            owner_context = 1

        other_names = sorted(
            name for name, count in contextual_names.items()
            if name != owner_name and count > 0
        )
        # Treat very small teams (1–2 consistently mentioned people) as effectively
        # “solo-owned” for calling purposes.
        small_team = len(contextual_names) <= 2

        if mention_count <= 1:
            confidence = min(confidence, 0.3)
            reason = (reason + " | Name appears only once in reviews").strip(" |")

        if mention_count == 0:
            owner_name = None
            solo = False
            confidence = min(confidence, 0.2)
            reason = (reason + " | Owner name is not supported by review text").strip(" |")
        elif owner_name_matches_business_name(owner_name, business_name) and owner_context == 0:
            owner_name = None
            solo = False
            confidence = min(confidence, 0.2)
            reason = (reason + " | Matched the company name, not a person mentioned in reviews").strip(" |")
        elif owner_is_paired_with_other_name(reviews_text, owner_name, other_names) and not small_team:
            # Even if paired, if the owner name dominates, still call
            if mention_count >= 4 and mention_count >= max((contextual_names.get(n, 0) for n in other_names), default=0) * 2:
                confidence = min(confidence, max(confidence, 0.7))
                reason = (reason + f" | Owner paired with staff but dominates mentions ({mention_count}x)").strip(" |")
            else:
                solo = False
                confidence = min(confidence, 0.35)
                reason = (reason + f" | Owner is repeatedly paired with another staff name: {', '.join(other_names[:2])}").strip(" |")
        elif len(other_names) >= 3 and not small_team:
            # Only force NO if 3+ other names AND owner doesn't clearly dominate
            other_max = max((contextual_names.get(n, 0) for n in other_names), default=0)
            if mention_count >= 4 and mention_count >= other_max * 2:
                # Owner dominates despite multiple staff — still a callable lead
                confidence = min(confidence, max(confidence, 0.7))
                reason = (reason + f" | Multiple staff but {owner_name} dominates ({mention_count} vs {other_max})").strip(" |")
            else:
                solo = False
                confidence = min(confidence, 0.35)
                reason = (reason + f" | Multiple service names found in reviews: {', '.join(other_names[:3])}").strip(" |")
        elif len(other_names) == 2 and not small_team:
            # Two other names: mild penalty, don't force NO
            confidence = min(confidence, 0.55)
            reason = (reason + f" | A couple of other staff names appear: {', '.join(other_names[:2])}").strip(" |")
        elif len(other_names) == 1:
            if small_team:
                # Example: “Jason and Teresa” – two-person shop; still call this.
                # Two-person shop (e.g. Randy and Mike, Josh and Danny) – still call and ask for one.
                confidence = min(confidence, max(confidence, 0.8))
                reason = (reason + f" | Two-person owner-style team detected: {owner_name} and {other_names[0]}").strip(" |")
                solo = True
            elif owner_context <= 1:
                confidence = min(confidence, 0.55)
                reason = (reason + f" | Another staff name also appears: {other_names[0]}").strip(" |")

    # Fallback: if the LLM did not return a usable owner but the reviews clearly
    # talk about one dominant person (e.g. “Jeff and his team”), infer that as
    # the owner so we do not miss good leads.
    #
    # IMPORTANT: keep this conservative. Never flip obvious multi-staff
    # businesses into "solo" just because one staff name is mentioned.
    if not owner_name:
        contextual_names = extract_contextual_person_names(reviews_text)
        if contextual_names:
            # Allow fallback when one name clearly dominates, even with multiple staff.
            if len(contextual_names) <= 4:
                # Block fallback for clearly multi-provider/professional settings.
                role_block = (" dr.", "dr ", "dentist", "hygienist", "technician", "trainee")
                if any(rb in review_lower for rb in role_block) and len(extract_simple_first_names(reviews_text)) >= 2:
                    # Keep as not-solo; do not infer an owner name from staff mentions.
                    pass
                else:
                    dominant_name, dominant_count = max(contextual_names.items(), key=lambda kv: kv[1])
                    total_mentions = sum(int(v) for v in contextual_names.values()) or 0
                    dominant_ratio = (dominant_count / total_mentions) if total_mentions else 0.0
                    # If it's a 2-person shop (e.g. spouses/partners), allow less dominance.
                    min_ratio = 0.55 if len(contextual_names) == 1 else 0.45
                    owner_hint = ("owner" in review_lower) or ("ask for" in review_lower)
                    if (
                        (dominant_count >= 2 or (len(contextual_names) == 2 and owner_hint and total_mentions >= 2))
                        and (dominant_ratio >= min_ratio or owner_hint)
                        and owner_has_person_context(reviews_text, dominant_name)
                    ):
                        owner_name = dominant_name
                        solo = True
                        confidence = max(confidence, 0.8)
                        reason = (
                            reason
                            + f" | Fallback owner inferred from reviews: {owner_name} dominates owner-like mentions"
                        ).strip(" |")
            # Partner-owners fallback: if the reviews explicitly say "owners" and only
            # two people are mentioned, treat as a call-worthy owner-run shop even
            # without a dominant single name.
            if not owner_name and "owner" in review_lower and len(contextual_names) == 2:
                names = sorted(contextual_names.items(), key=lambda kv: (-int(kv[1]), kv[0]))
                picked = names[0][0]
                if owner_has_person_context(reviews_text, picked):
                    owner_name = picked
                    solo = True
                    confidence = max(confidence, 0.8)
                    reason = (reason + f" | Two-owner shop inferred from reviews: {', '.join(n for n, _c in names)}").strip(" |")

            # Last resort for partner owners: if reviews contain an explicit "A and B"
            # name pair plus owner-style language, infer a call-worthy small shop.
            if not owner_name and ("owner" in review_lower or "ask for" in review_lower):
                pairs = re.findall(r"\b([A-Z][a-z]{1,23})\s+(?:and|&)\s+([A-Z][a-z]{1,23})\b", reviews_text)
                if pairs:
                    a, b = pairs[0]
                    a_n = normalize_person_name(a)
                    b_n = normalize_person_name(b)
                    if a_n and b_n and owner_has_person_context(reviews_text, a_n):
                        owner_name = a_n
                        solo = True
                        confidence = max(confidence, 0.8)
                        reason = (reason + f" | Two-owner name pair found in reviews: {a_n} and {b_n}").strip(" |")

    # Personalized trainer model overlay (learned from your yes/no labels).
    # Blends the trainer signal with the LLM detection instead of overriding.
    # The trainer weight scales with the number of labels — with < 100 labels,
    # the model is noisy and should only nudge the score, not override it.
    pref_prob = score_would_call_probability(reviews_text, business_name) if reviews_text else None
    if pref_prob is not None:
        # Weight: 0.3 at 50 labels, 0.5 at 100 labels, 0.7 at 200+ labels
        _model = load_review_preference_model()
        _n_labels = int((_model or {}).get("n_raw_labels", 50))
        _trainer_weight = min(0.7, max(0.2, _n_labels / 200.0))
        # Blend: weighted average of existing confidence and trainer probability
        blended = confidence * (1 - _trainer_weight) + pref_prob * _trainer_weight
        if pref_prob >= 0.60:
            confidence = max(confidence, min(0.95, blended))
            if owner_name and owner_has_person_context(reviews_text, owner_name):
                solo = True
            reason = (reason + f" | Trainer model suggests would-call ({pref_prob:.2f}, weight={_trainer_weight:.2f})").strip(" |")
        elif pref_prob <= 0.40:
            confidence = min(confidence, max(0.15, blended))
            if not owner_name:
                solo = False
            reason = (reason + f" | Trainer model suggests avoid-call ({pref_prob:.2f})").strip(" |")

    # STRICT NAME ENFORCEMENT
    # If we made it all the way down here and STILL don't have an actionable name,
    # completely override any statistical trainer models or fallbacks and push it to the NO pile.
    # The user's workflow demands a name to ask for in order to cold-call, so NO NAME = NO LEAD.
    #
    # EXCEPTION: If the trainer model is highly confident (≥0.80) that this is a
    # would-call business AND there is a dominant person name in the reviews,
    # rescue the lead by using that contextual name. This prevents the strict
    # enforcement from killing leads that the trainer correctly identified but
    # Gemini failed to parse a name for.
    _owner_check = str(owner_name or "").strip().lower()
    if not _owner_check or _owner_check in ("unknown", "none", "null"):
        rescued = False
        if pref_prob is not None and pref_prob >= 0.80:
            rescue_names = extract_contextual_person_names(reviews_text)
            if rescue_names:
                best_name, best_count = max(rescue_names.items(), key=lambda kv: kv[1])
                if best_count >= 2 and owner_has_person_context(reviews_text, best_name):
                    owner_name = best_name
                    solo = True
                    confidence = max(confidence, 0.75)
                    reason = (reason + f" | Trainer-rescued: high trainer prob ({pref_prob:.2f}) + dominant name '{best_name}' in reviews").strip(" |")
                    rescued = True
        if not rescued:
            owner_name = None
            solo = False
            confidence = min(confidence, 0.2)
            if not reason:
                reason = "No clear owner name found in reviews"

    return {
        "owner_name": owner_name,
        "solo": solo,
        "confidence": max(0.0, min(confidence, 1.0)),
        "reason": reason[:240],
    }


def normalize_place_href(href: str | None) -> str:
    cleaned = (href or "").strip()
    if not cleaned:
        return ""
    if cleaned.startswith("/"):
        cleaned = "https://www.google.com" + cleaned
    if "/maps/place/" not in cleaned:
        return ""
    return cleaned


def normalize_name_for_match(value: str | None) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()
    return re.sub(r"\s+", " ", cleaned)


def names_roughly_match(left: str | None, right: str | None) -> bool:
    a = normalize_name_for_match(left)
    b = normalize_name_for_match(right)
    if not a or not b:
        return False
    return a == b or a in b or b in a


def is_review_metadata_line(value: str | None) -> bool:
    cleaned = re.sub(r"[\ue000-\uf8ff]", " ", str(value or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -|.:")
    if not cleaned:
        return True
    low = cleaned.lower()
    if re.fullmatch(r"(?:local guide\s*[·•]\s*)?\d+\s+reviews?(?:\s*[·•]\s*\d+\s+photos?)?(?:\s*[·•]\s*\d+\s+videos?)?", low):
        return True
    if re.fullmatch(r"\d+\s+(?:day|days|week|weeks|month|months|year|years)\s+ago", low):
        return True
    if re.search(r"\bmentioned\s+in\s+\d+\s+reviews?\b", low):
        return True
    if re.fullmatch(r"(?:[a-z0-9][a-z0-9'’.&-]*\s+){1,5}\d+\s+reviews?(?:\s*[·•]\s*\d+\s+photos?)?(?:\s*[·•]\s*(?:local guide|\d+\s+photos?))?", low):
        return True
    if re.fullmatch(r"(?:[a-z0-9][a-z0-9'’.&-]*\s+){1,5}\d+\s+photos?", low):
        return True
    # Only mark as metadata if the line is PURELY a reviewer profile/count with no real content.
    # Do NOT drop short but real reviews like "Great work!" or "5 star service, highly recommend!"
    if (re.fullmatch(r"local guide\s*[^\w]*.*", low)
            and not re.search(r"[.!?]", cleaned)
            and len(cleaned) <= 120):
        return True
    # "Lia F. Local Guide · 420 reviews · 2,991 photos" — name + Local Guide badge + counts
    if (re.search(r"\blocal guide\b", low)
            and re.search(r"\b\d+\s+reviews?\b", low)
            and len(cleaned) <= 160):
        return True
    # Google Maps promotional / UI text
    if re.search(r"get the most out of google", low):
        return True
    return False


def is_business_card_snippet(value: str | None) -> bool:
    cleaned = re.sub(r"[\ue000-\uf8ff]", " ", str(value or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return True
    low = cleaned.lower()
    if re.search(r"\b[0-5]\.\d\s*\(\d{1,3}(?:,\d{3})*\)", cleaned):
        return True
    if re.search(r"\(\d{3}\)\s*\d{3}-\d{4}", cleaned):
        return True
    if re.search(r"\b(open|closed)\b.*\b\d{1,2}\s?(?:am|pm)\b", low):
        return True
    # Hours-of-operation block: "SundayClosed Monday9 AM..." or "Monday 9 AM – 5 PM"
    if re.search(r"\b(sunday|monday|tuesday|wednesday|thursday|friday|saturday)", low) and re.search(r"\d+\s*(?:am|pm)", low) and len(cleaned) <= 300:
        return True
    # Hours with "Open 24 hours" pattern: "SundayOpen 24 hours MondayOpen 24 hours..."
    if re.search(r"\b(sunday|monday|tuesday|wednesday|thursday|friday|saturday)", low) and re.search(r"open\s+24\s+hours", low) and len(cleaned) <= 300:
        return True
    # Google Plus Code: "WHGX+H2 El Paso, Texas"
    if re.match(r"^[a-z0-9]{4,8}\+[a-z0-9]{1,4}\s", low) and len(cleaned) <= 80:
        return True
    # Google boilerplate disclaimer
    if re.search(r"reviews\s+are\s+automatically\s+processed\s+to\s+detect", low):
        return True
    # Pure address: "1234 Street Name, City, ST 12345"
    if re.match(r"^\d+\s+[\w\s]+(?:ave|st|blvd|dr|rd|way|ct|ln|pl|pkwy|cir)\b", low) and re.search(r"\b[a-z]{2}\s+\d{5}\b", low) and len(cleaned) <= 200:
        return True
    # In-store shopping / pickup / delivery (Google business info)
    if re.search(r"\b(in-store shopping|in-store pickup|delivery)\b", low) and len(cleaned) <= 120:
        return True
    if re.search(r"\b(car detailing service|flooring store|contractor|plumber|electrician|hvac|roofing contractor|garage door supplier|pressure washing service)\b", low) and len(cleaned) <= 200:
        return True
    # Google Review Highlights / Topics widget: no sentence punctuation, contains
    # structured label pairs like "Price assessment Great price Services Power/pressure washing"
    if re.search(r"\b(price assessment|service assessment|quality assessment)\b", low):
        return True
    if re.search(r"\bservices\b.*\bwashing\b", low) and not re.search(r"[.!?]", cleaned) and len(cleaned) < 120:
        return True
    # Google Maps promotional / UI text
    if re.search(r"get the most out of google", low):
        return True
    if re.search(r"\b(sign in|create an account|download the app)\b", low) and len(cleaned) < 80:
        return True
    return False


def _is_review_highlight_fragment(value: str) -> bool:
    """Detect Google Review Highlights / Topics widget fragments.

    These are short, single-sentence quoted excerpts from actual reviews that
    Google displays as summary snippets.  They are NOT full reviews and must be
    dropped so they don't inflate the snippet count.

    Characteristics:
    - Typically one sentence (no paragraph structure).
    - Often ≤ 120 chars.
    - The raw text often arrives wrapped in literal double-quotes.
    - They contain no reviewer context (name, date, star rating).
    """
    cleaned = re.sub(r"\s+", " ", value).strip()
    # Strip surrounding quotes if present
    if cleaned.startswith('"') and cleaned.endswith('"'):
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        return False
    # A single short sentence (≤ 120 chars) with exactly one sentence-ending
    # punctuation mark or none at all is likely a highlight fragment.
    # Real reviews almost always exceed 120 chars or have multiple sentences.
    if len(cleaned) <= 120:
        sentence_count = len(re.findall(r"[.!?]+", cleaned))
        if sentence_count <= 1:
            return True
    return False


def clean_extracted_review_snippet(value: str | None) -> str:
    text = re.sub(r"[\ue000-\uf8ff]", " ", str(value or ""))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    quoted_match = re.search(r'photo of reviewer who wrote\s+"([^\"]{20,400})"', text, flags=re.IGNORECASE)
    if quoted_match:
        text = quoted_match.group(1)
    # Detect if the entire raw text is a quoted fragment (Google Review Highlights)
    stripped = text.strip()
    _is_pure_quoted = (stripped.startswith('"') and stripped.endswith('"')
                       and stripped.count('"') == 2)
    lines = [re.sub(r"\s+", " ", line).strip(" -|") for line in text.split("\n")]
    lines = [line for line in lines if line]
    # Strip reviewer name + metadata prefix from each line BEFORE metadata-line detection
    # "Name Name Local Guide · N reviews · N photos N months ago ActualReview"
    _meta_prefix_re = re.compile(
        r"^(?:[A-Z][a-z]+(?:\s+[A-Z][a-z'.]+){0,3}\s+)?(?:Local\s+Guide\s*[·•]\s*)?(?:\d+\s+reviews?\s*[·•]?\s*)?(?:\d+\s+photos?\s*[·•]?\s*)?(?:(?:\d+|a)\s+(?:day|week|month|year)s?\s+ago\s*)"
    )
    lines = [_meta_prefix_re.sub("", line).strip() or line for line in lines]
    while lines and is_review_metadata_line(lines[0]):
        lines.pop(0)
    while lines and is_review_metadata_line(lines[-1]):
        lines.pop()
    cleaned_lines = [line for line in lines if not is_review_metadata_line(line)]
    cleaned = re.sub(r"\s+", " ", " ".join(cleaned_lines)).strip()
    cleaned = re.sub(r"(?:\.\.\.\s*more|…\s*more|more)\s*$", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"(?:\.\.\.|…)\s*$", "", cleaned).strip()
    # Strip owner reply text that may have been concatenated
    cleaned = re.sub(r"\bresponse\s+from\s+the\s+owner\b.*$", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\(owner\)\s*.*$", "", cleaned, flags=re.IGNORECASE).strip()
    # Strip Google Review Topics/Highlights widget text appended to reviews
    cleaned = re.sub(r"\s*(?:Price|Service|Quality)\s+assessment\b.*$", "", cleaned, flags=re.IGNORECASE).strip()
    # Strip "Like Share" / "+N Like Share" action buttons from end
    cleaned = re.sub(r"\s*\+?\d*\s*Like\s+Share\s*$", "", cleaned, flags=re.IGNORECASE).strip()
    # Strip "Hover to react" button text
    cleaned = re.sub(r"\s*Hover\s+to\s+react\s*$", "", cleaned, flags=re.IGNORECASE).strip()
    # Final pass: strip reviewer metadata prefix from joined text
    cleaned = _meta_prefix_re.sub("", cleaned).strip()
    if not cleaned or is_review_metadata_line(cleaned) or is_business_card_snippet(cleaned):
        return ""
    # Drop Google Review Highlights widget fragments (short single-sentence quotes)
    if _is_pure_quoted and _is_review_highlight_fragment(cleaned):
        return ""
    # Also drop if the cleaned text itself is still wrapped in quotes (highlight fragment)
    if cleaned.startswith('"') and cleaned.endswith('"') and cleaned.count('"') == 2:
        inner = cleaned[1:-1].strip()
        if inner and _is_review_highlight_fragment(inner):
            return ""
    return cleaned


def _is_substring_of_existing(candidate: str, existing: list[str]) -> bool:
    """Return True if *candidate* is a substring of any item in *existing*,
    OR if any existing item is a substring of *candidate* (catches duplicates
    where one version has extra metadata prepended/appended)."""
    low = candidate.lower()
    for item in existing:
        item_low = item.lower()
        if low in item_low and len(low) < len(item_low):
            return True
        if item_low in low and len(item_low) < len(low):
            return True
    return False


def sanitize_review_snippets(snippets: list[str], max_items: int | None = None) -> list[str]:
    import logging as _logging
    _log = _logging.getLogger("solo_app.reviews")
    cleaned_items: list[str] = []
    seen = set()
    for idx, snippet in enumerate(snippets):
        cleaned = clean_extracted_review_snippet(snippet)
        if not cleaned:
            _log.info("sanitize_drop idx=%d reason=empty raw=%r", idx, (snippet or "")[:200])
            continue
        if re.search(r"\bresponse\s+from\s+the\s+owner\b", cleaned, flags=re.IGNORECASE):
            _log.info("sanitize_drop idx=%d reason=owner_reply cleaned=%r", idx, cleaned[:200])
            continue
        # Catch owner replies that don't use the "response from the owner" marker.
        # These typically start with grateful/thank-you language addressing a reviewer.
        if re.search(
            r"^(we(?:'re|'re)?\s+(?:incredibly\s+)?grateful\s+for\s+your|"
            r"thank\s+you\s+(?:so\s+much\s+)?for\s+(?:your\s+)?(?:kind\s+)?(?:review|words|feedback)|"
            r"thanks?\s+for\s+(?:the\s+)?(?:wonderful|great|amazing|kind)\s+(?:review|words|feedback)|"
            r"we\s+appreciate\s+(?:your|the)\s+(?:kind\s+)?(?:review|words|feedback))",
            cleaned, flags=re.IGNORECASE,
        ):
            _log.info("sanitize_drop idx=%d reason=owner_reply_pattern cleaned=%r", idx, cleaned[:200])
            continue
        key = cleaned.lower()
        if key in seen:
            _log.info("sanitize_drop idx=%d reason=duplicate cleaned=%r", idx, cleaned[:80])
            continue
        # Drop if this snippet is a substring of an already-accepted review
        if _is_substring_of_existing(cleaned, cleaned_items):
            _log.info("sanitize_drop idx=%d reason=substring_dup cleaned=%r", idx, cleaned[:80])
            continue
        seen.add(key)
        cleaned_items.append(cleaned)
        if max_items is not None and len(cleaned_items) >= max_items:
            break
    return cleaned_items


def detail_page_matches_candidate(
    detail_name: str | None,
    expected_name: str | None,
    place_url: str | None,
    expected_place_url: str | None,
) -> bool:
    if expected_name and not names_roughly_match(detail_name, expected_name):
        return False
    normalized_place_url = normalize_place_href(place_url)
    if expected_place_url and normalized_place_url and normalized_place_url != expected_place_url:
        return False
    return True

# ---------------------------------------------------------------------------
# Gemini extraction + rules owner detection (primary scorer)
# ---------------------------------------------------------------------------
_GEMINI_CLIENT = None
_GEMINI_MODEL = "gemini-2.5-flash-lite"

_GEMINI_EXTRACTION_PROMPT = """Extract information from business reviews. Do NOT decide yes/no — just extract facts.

For each person's name mentioned in the reviews, report:
- name: the person's first name
- mentions: how many reviews mention this name
- role: "owner" if reviews say they own/run the business, "worker" if they do the hands-on work, "office" if they handle calls/scheduling/reception, "unknown" if unclear

Also report:
- plural_pronouns: count of reviews that use "they", "the team", "their crew", "these guys" to refer to the business
- singular_pronouns: count of reviews that use "he", "she", "him", "her" to refer to one person
- owner_mentioned: true if any review says "the owner", "owner-operated", "owns the business"
- gatekeeper: true if reviews mention "dispatcher", "receptionist", "front desk", "office staff", "answering service", "in the office"
- total_reviews: total number of reviews provided

Output ONLY JSON:
{"names": [{"name": "X", "mentions": N, "role": "owner|worker|office|unknown"}], "plural_pronouns": N, "singular_pronouns": N, "owner_mentioned": true/false, "gatekeeper": true/false, "total_reviews": N}"""


def _get_gemini_client():
    global _GEMINI_CLIENT
    if _GEMINI_CLIENT is None:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key or _genai_module is None:
            return None
        _GEMINI_CLIENT = _genai_module.Client(api_key=api_key)
    return _GEMINI_CLIENT


def _call_gemini_extraction(reviews_text: str, business_name: str, retries: int = 3) -> dict | None:
    """Call Gemini flash-lite to extract structured features from reviews."""
    _log = get_logger("gemini")
    client = _get_gemini_client()
    if not client:
        _log.error("Gemini client is None for '%s' (genai_module=%s, api_key_set=%s)",
                    business_name[:40], _genai_module is not None, bool(os.getenv("GOOGLE_API_KEY")))
        return None
    if _genai_types is None:
        _log.error("_genai_types is None — google-genai types import failed")
        return None
    types = _genai_types
    prompt = _GEMINI_EXTRACTION_PROMPT + f'\n\nBusiness: "{business_name}"\n\nREVIEWS:\n{reviews_text[:6000]}\n\nExtract facts as JSON. Do NOT decide would_call — just extract.'
    for attempt in range(retries):
        try:
            _log.info("Gemini API call attempt %d/%d for '%s' (prompt_len=%d)",
                       attempt + 1, retries, business_name[:40], len(prompt))
            response = client.models.generate_content(
                model=_GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0,
                    max_output_tokens=1024,
                ),
            )
            raw_text = response.text
            _log.info("Gemini raw response for '%s': %s", business_name[:40],
                       (raw_text[:300] if raw_text else "<None>"))
            content = (raw_text or "").strip()
            if not content:
                _log.warning("Gemini returned EMPTY content for '%s'", business_name[:40])
                return None
            content = re.sub(r"^```(?:json)?\s*", "", content)
            content = re.sub(r"\s*```\s*$", "", content)
            parsed = json.loads(content)
            _log.info("Gemini extraction OK for '%s': %s", business_name[:40], str(parsed)[:200])
            return parsed
        except json.JSONDecodeError as e:
            _log.error("JSON parse failed for '%s': %s — raw content: %s",
                        business_name[:40], e, content[:300])
            return None
        except Exception as e:
            _log.error("Gemini API exception for '%s' (attempt %d/%d): %s: %s",
                        business_name[:40], attempt + 1, retries, type(e).__name__, str(e)[:300])
            if "503" in str(e) and attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            return None
    return None


def _decide_would_call(extraction: dict) -> tuple[bool, str | None, str, float]:
    """Deterministic decision based on extracted features.
    Returns (would_call, person_name, reason, confidence_score)."""
    if not extraction:
        return False, None, "extraction failed", 0.0

    names = extraction.get("names", [])
    plural = extraction.get("plural_pronouns", 0)
    singular = extraction.get("singular_pronouns", 0)
    owner_mentioned = extraction.get("owner_mentioned", False)
    gatekeeper = extraction.get("gatekeeper", False)
    total_reviews = extraction.get("total_reviews", 0)

    named = [n for n in names if n.get("mentions", 0) >= 1]
    unique_count = len(named)

    top = max(named, key=lambda x: x.get("mentions", 0)) if named else None
    top_name = top["name"] if top else None
    top_mentions = top.get("mentions", 0) if top else 0
    top_role = top.get("role", "unknown") if top else "unknown"

    owner_names = [n for n in named if n.get("role") == "owner"]
    worker_names = [n for n in named if n.get("role") == "worker"]
    office_names = [n for n in named if n.get("role") == "office"]

    second = sorted(named, key=lambda x: x.get("mentions", 0), reverse=True)[1] if len(named) >= 2 else None
    second_mentions = second.get("mentions", 0) if second else 0
    dominant = top_mentions >= 3 and top_mentions >= second_mentions * 2

    # Rule 1: No names at all → NO
    if unique_count == 0:
        return False, None, "no names mentioned", 0.1

    # Rule 2: Very dominant name (5+ mentions, 3x others) → YES
    very_dominant = top_mentions >= 5 and (second_mentions == 0 or top_mentions >= second_mentions * 3)
    if very_dominant:
        return True, top_name, f"very dominant name ({top_mentions} mentions)", 0.95

    # Rule 3: 4+ different names → staffed → NO
    if unique_count >= 4:
        if top_mentions >= 4 and top_mentions >= second_mentions * 2:
            return True, top_name, f"dominant name ({top_mentions}x) despite {unique_count} names", 0.85
        return False, top_name, f"{unique_count} different names = staffed operation", 0.15

    # Rule 4: Gatekeeper/office staff → NO (unless dominant owner/unknown overrides)
    micro_solo = total_reviews <= 3 and unique_count == 1 and top_mentions >= 2
    if gatekeeper or len(office_names) >= 1:
        if dominant and (top_role in ("owner", "unknown") or owner_mentioned):
            return True, top_name, f"dominant name overrides gatekeeper ({top_mentions} mentions)", 0.75
        if micro_solo:
            return True, top_name, f"micro business — {top_name} likely answers ({top_mentions}/{total_reviews})", 0.75
        return False, top_name, "gatekeeper/office staff detected", 0.2

    # Rule 5: Explicit owner + small team → YES
    max_worker_m = max((n.get("mentions", 0) for n in worker_names), default=0)
    big_operation = max_worker_m >= top_mentions and plural >= 3 and unique_count >= 3
    if owner_mentioned and top_name and unique_count <= 3 and not big_operation:
        if top_role == "owner" or (owner_names and top_name == owner_names[0].get("name")):
            return True, top_name, "identified owner", 0.9 if unique_count < 3 else 0.75
        if top_mentions >= 2:
            return True, top_name, f"owner mentioned + {top_name} prominent ({top_mentions}x)", 0.75
    if owner_names and owner_names[0].get("mentions", 0) >= 2 and unique_count <= 3 and not big_operation:
        return True, owner_names[0]["name"], "identified as owner", 0.9

    # Rule 6: Dominant name (3+ mentions, 2x others) → YES
    if dominant and unique_count <= 3:
        if top_role == "worker" and len(worker_names) >= 2:
            other_worker_max = max((w.get("mentions", 0) for w in worker_names if w.get("name") != top_name), default=0)
            if other_worker_max >= 2 and top_mentions < other_worker_max * 2:
                return False, top_name, "multiple prominent workers = staffed", 0.3
        if top_mentions <= 3 and top_role == "worker" and plural >= 4 and singular <= plural // 2:
            return False, top_name, "worker with heavy team language", 0.3
        if second_mentions >= 3 and unique_count >= 3:
            return False, top_name, "multiple prominent names = team operation", 0.3
        return True, top_name, f"dominant name ({top_mentions} mentions)", 0.9

    # Rule 7: 3 different names → likely staffed
    if unique_count == 3:
        if top_mentions >= 3:
            third = sorted(named, key=lambda x: x.get("mentions", 0), reverse=True)[2]
            third_mentions = third.get("mentions", 0)
            if second_mentions >= 3 and third_mentions >= 2:
                return False, top_name, "3 prominent names = team operation", 0.25
            return True, top_name, f"dominant name despite 3 names ({top_mentions} mentions)", 0.85
        return False, top_name, "3 different names = likely staffed", 0.3

    # Rule 8: Name appears only once in many reviews → not confident
    if top_mentions <= 1 and total_reviews >= 6:
        return False, top_name, f"name appears only {top_mentions}x in {total_reviews} reviews", 0.3

    # Rule 9: Plural pronouns dominate with no clear owner
    if plural >= 3 and not owner_mentioned and top_mentions <= 2:
        return False, top_name, "plural pronouns dominate, no clear owner", 0.25

    # Rule 10: Two workers doing same job
    if unique_count == 2 and len(worker_names) == 2 and top_mentions < 3:
        return False, top_name, "two workers doing same job = staffed", 0.3

    # Rule 11: One name with 2+ mentions → YES
    if top_mentions >= 2:
        return True, top_name, f"name appears {top_mentions} times", 0.85

    # Rule 12: Micro business (few reviews) with a name → YES
    if total_reviews <= 5 and top_name:
        return True, top_name, "micro business with identifiable contact", 0.75

    # Rule 13: Single mention in many reviews → NO
    if top_mentions <= 1:
        return False, top_name, "name not prominent enough", 0.3

    return False, top_name, "insufficient signals", 0.3


def detect_owner_with_gemini(reviews_text: str, business_name: str = "") -> dict:
    """Use Gemini flash-lite extraction + deterministic rules to detect callable owner.
    Returns dict with owner_name, solo, confidence, reason."""
    if not reviews_text or len(reviews_text.strip()) < 50:
        return {"owner_name": None, "solo": False, "confidence": 0.0, "reason": "Insufficient review text"}

    # Clean reviews the same way as training
    try:
        review_list = json.loads(reviews_text) if reviews_text.strip().startswith("[") else None
    except (json.JSONDecodeError, ValueError):
        review_list = None

    if review_list and isinstance(review_list, list):
        clean = [_clean_trainer_review_text(str(x)) for x in review_list]
        clean_text = "\n---\n".join(c for c in clean if c)
    else:
        clean_text = reviews_text

    extraction = _call_gemini_extraction(clean_text[:6000], business_name)
    if extraction is None:
        return {"owner_name": None, "solo": False, "confidence": 0.0, "reason": "Gemini extraction failed"}

    would_call, person_name, reason, confidence = _decide_would_call(extraction)

    return {
        "owner_name": person_name if would_call else (person_name or None),
        "solo": would_call,
        "confidence": confidence,
        "reason": f"[Gemini] {reason}",
    }


def detect_owner(reviews_text: str, business_name: str = "") -> dict:
    """Primary owner detection via Google Gemini."""
    _log = get_logger("owner_detection")
    if not os.getenv("GOOGLE_API_KEY"):
        _log.warning("No GOOGLE_API_KEY set — owner detection disabled for '%s'", business_name[:40])
        return {"owner_name": None, "solo": False, "confidence": 0.0, "reason": "GOOGLE_API_KEY not set"}
    result = detect_owner_with_gemini(reviews_text, business_name)
    _log.info("Gemini detection for '%s': solo=%s conf=%.2f reason=%s",
              business_name[:40], result.get("solo"), result.get("confidence", 0), result.get("reason", "")[:80])
    return result


def scrape_dataforseo(
    *,
    city: str,
    niche: str,
    max_businesses: int | None,
    maps_depth: int = 100,
    progress_callback=None,
    status_callback=None,
    dataforseo_location_name: str,
    reviews_depth: int,
    reviews_priority: int,
    target_leads: int | None = None,
) -> list[dict]:
    _log = get_logger("dataforseo")
    login = (os.getenv("DATAFORSEO_LOGIN") or "").strip()
    password = (os.getenv("DATAFORSEO_PASSWORD") or "").strip()
    if not login or not password:
        raise RuntimeError("Missing DATAFORSEO_LOGIN / DATAFORSEO_PASSWORD in environment (.env)")

    def update_status(msg):
        if status_callback:
            status_callback(msg)

    def update_progress(pct, msg=None):
        if progress_callback:
            progress_callback(pct, msg)

    keyword = f"{niche} in {city}"
    update_status("DataForSEO: fetching Google Maps results...")
    update_progress(0.1, "DataForSEO: maps search")
    places = maps_search(
        login=login,
        password=password,
        keyword=keyword,
        location_name=dataforseo_location_name,
        language_code="en",
        depth=maps_depth,
    )
    _log.info("maps_search returned %d places for '%s'", len(places), keyword)

    # Filter obvious non-targets before paying for reviews.
    filtered_places = []
    skipped_no_reviews = 0
    skipped_review_range = 0
    skipped_hours = 0
    for p in places:
        rc = int(p.reviews_count or 0)
        if rc <= 0:
            skipped_no_reviews += 1
            continue
        # Drop businesses outside the 2–120 review window.
        if rc < MIN_REVIEWS or rc > MAX_REVIEWS:
            skipped_review_range += 1
            continue
        # NEW: only consider businesses whose local work hours show closing around 5–6pm.
        if not closes_between_5_and_6_local(getattr(p, "work_hours", None)):
            skipped_hours += 1
            continue
        filtered_places.append(p)
    _log.info("Filtering: %d passed, %d no reviews, %d outside %d-%d range, %d failed hours filter",
              len(filtered_places), skipped_no_reviews, skipped_review_range, MIN_REVIEWS, MAX_REVIEWS, skipped_hours)

    if max_businesses is None:
        places = filtered_places
        _log.info("Processing all %d filtered businesses (no cap)", len(places))
    else:
        places = filtered_places[:max_businesses]
        _log.info("Processing %d businesses (cap=%d)", len(places), max_businesses)

    results: list[dict] = []
    rows_for_owner: list[tuple[int, str]] = []
    reviews_fetched_count = 0
    reviews_empty_count = 0
    reviews_error_count = 0

    # --- Batch-post all review tasks at once, then poll in parallel ---
    update_status(f"DataForSEO: posting {len(places)} review tasks...")
    update_progress(0.10, f"Posting {len(places)} review tasks")

    review_reqs = [
        ReviewRequest(index=idx, place_id=p.place_id, cid=p.cid, keyword_fallback=p.title)
        for idx, p in enumerate(places)
    ]
    try:
        batch_results = fetch_reviews_batch(
            login=login,
            password=password,
            requests_list=review_reqs,
            location_name=dataforseo_location_name,
            language_code="en",
            depth=reviews_depth,
            priority=reviews_priority,
        )
    except DataForSeoError as e:
        _log.error("Batch review fetch failed entirely: %s", str(e)[:300])
        batch_results = {}

    update_status(f"DataForSEO: processing {len(places)} results...")
    update_progress(0.70, "Building rows")

    for idx, p in enumerate(places):
        reviews_texts, debug_reviews_payload = batch_results.get(idx, ([], {"error": "not in batch"}))

        if isinstance(debug_reviews_payload, dict) and "error" in debug_reviews_payload:
            reviews_error_count += 1
            _log.error("fetch_reviews FAILED for '%s': %s", p.title[:40], debug_reviews_payload["error"])
            reviews: list[str] = []
        elif reviews_texts:
            reviews = reviews_texts
            reviews_fetched_count += 1
        else:
            reviews = []
            reviews_empty_count += 1
            _log.warning("fetch_reviews returned 0 reviews for '%s' (place_id=%s, cid=%s)",
                         p.title[:40], p.place_id, p.cid)

        reviews_text = "\n\n".join(reviews) if reviews else ""
        _log.info("[%d/%d] '%s': %d reviews fetched, %d chars text",
                  idx + 1, len(places), p.title[:35], len(reviews), len(reviews_text))

        # Extract owner name from reply signatures (free signal, no LLM needed)
        owner_answers = (debug_reviews_payload or {}).get("_owner_answers", [])
        reply_owner_name = extract_owner_name_from_replies(owner_answers) if owner_answers else None

        row = {
            "business_name": p.title,
            "address": p.address or "Not listed",
            "phone": p.phone or "Not listed",
            "website": p.website or "Not listed",
            "rating": float(p.rating_value) if p.rating_value is not None else None,
            "owner_name": "Unknown",
            "confidence_score": 0.0,
            "num_reviews": int(p.reviews_count or 0),
            "solo": False,
            "_reviews_text": reviews_text,
            "_reply_owner_name": reply_owner_name,
            "_debug": {
                "source": "dataforseo",
                "place_id": p.place_id,
                "cid": p.cid,
                "dataforseo_location_name": dataforseo_location_name,
                "reviews_depth": reviews_depth,
                "reviews_priority": reviews_priority,
                "review_snippet_count": len(reviews),
                "sample_review_snippets": reviews[:10],
                "dataforseo_reviews_payload": debug_reviews_payload,
                "reply_owner_name": reply_owner_name,
            },
        }
        results.append(row)
        rows_for_owner.append((len(results) - 1, p.place_id or p.cid or p.title))

    _log.info("Reviews summary: %d fetched OK, %d empty, %d errors out of %d businesses",
              reviews_fetched_count, reviews_empty_count, reviews_error_count, len(places))

    # Owner detection — run on every business that has review text.
    owner_candidates = [
        (i, key)
        for i, key in rows_for_owner
        if (results[i].get("_reviews_text") or "").strip()
    ]
    _log.info("Owner detection: %d/%d businesses have review text → running detection",
              len(owner_candidates), len(results))
    if len(owner_candidates) == 0 and len(results) > 0:
        _log.warning("NO businesses have review text! Owner detection will be SKIPPED for all %d businesses. "
                      "This is likely why all confidence_scores are 0.", len(results))

    if owner_candidates:
        update_status(f"Running owner detection in parallel ({OWNER_WORKERS} workers)...")
        qualified_so_far = 0
        stopped_early = False
        with ThreadPoolExecutor(max_workers=OWNER_WORKERS) as executor:
            future_map = {
                executor.submit(detect_owner, results[i]["_reviews_text"], results[i].get("business_name", "")): i
                for i, _key in owner_candidates
            }
            done = 0
            for fut in as_completed(future_map):
                i = future_map[fut]
                done += 1
                if stopped_early:
                    fut.cancel()
                    continue
                try:
                    det = fut.result()
                except Exception as exc:
                    det = {"owner_name": None, "solo": False, "confidence": 0.0, "reason": "Owner detection failed"}
                    _log.error("detect_owner EXCEPTION for '%s': %s", results[i].get("business_name", "?")[:40], str(exc)[:200])
                results[i]["owner_name"] = det.get("owner_name") or "Unknown"
                results[i]["confidence_score"] = det.get("confidence", 0)
                results[i]["solo"] = det.get("solo", False)
                _log.info("detect_owner '%s': owner=%s conf=%.2f solo=%s reason=%s",
                          results[i].get("business_name", "?")[:35],
                          results[i]["owner_name"], results[i]["confidence_score"],
                          results[i]["solo"], det.get("reason", "")[:80])

                # Fallback: if detection didn't find a name, try the reply signature name
                reply_name = results[i].get("_reply_owner_name")
                owner_check = str(results[i]["owner_name"]).strip().lower()
                if reply_name and owner_check in ("", "unknown", "none", "null"):
                    reviews_text = results[i].get("_reviews_text", "")
                    if owner_has_person_context(reviews_text, reply_name) or count_name_mentions(reviews_text, reply_name) >= 1:
                        results[i]["owner_name"] = reply_name
                        results[i]["solo"] = True
                        results[i]["confidence_score"] = max(results[i]["confidence_score"], 0.80)
                        det["reason"] = (det.get("reason", "") + f" | Owner name from reply signature: {reply_name}").strip(" |")
                        _log.info("Reply signature fallback for '%s': using '%s' (in reviews)", results[i].get("business_name", "?")[:35], reply_name)
                    elif reply_name:
                        # Name found in replies but not in reviews — still use it but lower confidence
                        results[i]["owner_name"] = reply_name
                        results[i]["solo"] = True
                        results[i]["confidence_score"] = max(results[i]["confidence_score"], 0.70)
                        det["reason"] = (det.get("reason", "") + f" | Owner name from reply signature only: {reply_name}").strip(" |")
                        _log.info("Reply signature fallback for '%s': using '%s' (NOT in reviews, conf=0.70)", results[i].get("business_name", "?")[:35], reply_name)

                results[i].setdefault("_debug", {})["owner_detection"] = {
                    "owner_name": results[i]["owner_name"],
                    "confidence_score": results[i]["confidence_score"],
                    "solo": results[i]["solo"],
                    "reason": det.get("reason", ""),
                }
                if is_qualified_lead_row(results[i]):
                    qualified_so_far += 1
                update_status(f"Owner detection {done}/{len(owner_candidates)} complete ({qualified_so_far} qualified)")
                if target_leads is not None and qualified_so_far >= target_leads and not stopped_early:
                    stopped_early = True
                    _log.info("Early stop: reached target_leads=%d after %d/%d owner detections", target_leads, done, len(owner_candidates))
                    for f in future_map:
                        if not f.done():
                            f.cancel()

    # Final summary
    qualified_count = sum(1 for r in results if is_qualified_lead_row(r))
    _log.info("PIPELINE COMPLETE: %d businesses → %d qualified leads (%.0f%%)",
              len(results), qualified_count, 100 * qualified_count / len(results) if results else 0)

    update_progress(1.0, "Complete")
    update_status("Scraping finished.")

    # cleanup
    for r in results:
        r.pop("_reviews_text", None)
        r.pop("_reply_owner_name", None)

    return results


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
from pathlib import Path


def _inject_tel_patch(tel_to_website: dict[str, str]) -> None:
    """Inject JS that patches window.open for tel: links + opens associated website in background."""
    import json
    import streamlit.components.v1 as components
    mapping_json = json.dumps(tel_to_website)
    components.html(
        f"""<script>
        var w = window.parent;
        w._telToWebsite = {mapping_json};
        if(!w._origWindowOpen) w._origWindowOpen = w.open.bind(w);
        w.open = function(url){{
            if(url && typeof url === 'string' && url.startsWith('tel:')){{
                var f = w.document.createElement('iframe');
                f.style.display = 'none';
                f.src = url;
                w.document.body.appendChild(f);
                setTimeout(function(){{ w.document.body.removeChild(f); }}, 2000);
                var site = w._telToWebsite[url];
                if(site){{
                    var bg = w._origWindowOpen(site, '_blank');
                    try {{ bg.blur(); }} catch(e){{}}
                    w.focus();
                    setTimeout(function(){{ w.focus(); }}, 50);
                    setTimeout(function(){{ w.focus(); }}, 150);
                }}
                return null;
            }}
            return w._origWindowOpen.apply(w, arguments);
        }};
        </script>""",
        height=0,
    )


def _inject_saas_theme() -> None:
    """Inject local CSS to give the app a SaaS-style shell."""
    try:
        css_path = Path(__file__).with_name("saas_theme.css")
        css = css_path.read_text(encoding="utf-8")
    except Exception:
        return
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    # tel: patch is injected per-table (needs phone→website mapping from data)


# ---------------------------------------------------------------------------
# Lead table helpers
# ---------------------------------------------------------------------------

def _maps_url_for(row: dict) -> str:
    from urllib.parse import quote_plus
    pid = (row.get("place_id") or "").strip()
    if pid:
        return f"https://www.google.com/maps/place/?q=place_id:{pid}"
    q = " ".join(filter(None, [
        str(row.get("business_name") or "").strip(),
        str(row.get("address") or "").strip(),
    ]))
    return f"https://www.google.com/maps/search/?api=1&query={quote_plus(q)}"


def _lead_label(row: dict) -> str:
    owner = str(row.get("owner_name") or "").strip()
    biz = str(row.get("business_name") or "").strip()
    if owner and owner.lower() not in ("unknown", "none", "null", ""):
        return f"{owner} – {biz}"
    return biz


def _normalize_website(val: str) -> str:
    v = val.strip()
    if not v or v.lower() in ("not listed", "none", "null", ""):
        return ""
    if not v.startswith(("http://", "https://")):
        v = "https://" + v.lstrip("/")
    return v


def _normalize_phone_display(val: str) -> str:
    v = str(val or "").strip()
    return v if v and v.lower() not in ("not listed", "none", "null", "") else ""


def _fmt_phone_us(raw: str) -> str:
    """Format a raw phone string as (xxx) xxx-xxxx. Falls back to raw if not 10 digits."""
    digits = "".join(ch for ch in (raw or "") if ch.isdigit())
    if len(digits) == 11 and digits[0] == "1":
        digits = digits[1:]
    if len(digits) == 10:
        return f"({digits[:3]}) {digits[3:6]}-{digits[6:]}"
    return raw


_LEAD_STATUS_OPTIONS = ["New", "Called", "No Answer", "Answered", "Interested", "Not Interested"]


def _render_open_details_block(row: dict, city_for_location: str, niche_for_industry: str) -> None:
    """Render a copy-paste-friendly block for a single lead. st.code gives a native copy button."""
    lead = _lead_label(row)
    maps_url = _maps_url_for(row)
    phone = _fmt_phone_us(_normalize_phone_display(str(row.get("phone") or ""))) or "—"
    website = _normalize_website(str(row.get("website") or "")) or "—"
    location = (city_for_location or "").strip() or "—"
    industry = (niche_for_industry or "").strip() or "—"
    block = (
        f"Lead: {lead}\n"
        f"Google Maps: {maps_url}\n"
        f"Phone: {phone}\n"
        f"Website: {website}\n"
        f"Location: {location}\n"
        f"Industry: {industry}"
    )
    st.code(block, language=None)


def _resolve_city_to_dataforseo_location(city: str) -> str:
    """Look up "City,State,Country" for DataForSEO via OpenStreetMap Nominatim.
    Cached per city in session_state. Falls back to "<city>,United States" on failure."""
    c = (city or "").strip()
    if not c:
        return ""
    cache = st.session_state.setdefault("_location_cache", {})
    key = c.lower()
    if key in cache:
        return cache[key]
    fallback = f"{c},United States"
    try:
        import urllib.parse
        import urllib.request
        url = (
            "https://nominatim.openstreetmap.org/search?"
            + urllib.parse.urlencode({"q": c, "format": "json", "addressdetails": 1, "limit": 1})
        )
        req = urllib.request.Request(url, headers={"User-Agent": "maps-leads-app/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data:
            addr = data[0].get("address", {}) or {}
            state = addr.get("state") or addr.get("region") or ""
            country = addr.get("country") or "United States"
            city_name = addr.get("city") or addr.get("town") or addr.get("village") or c
            parts = [p for p in (city_name, state, country) if p]
            resolved = ",".join(parts)
            cache[key] = resolved
            return resolved
    except Exception:
        pass
    cache[key] = fallback
    return fallback


def _df_to_xlsx_bytes(df: pd.DataFrame, sheet_name: str = "Leads") -> bytes:
    """Render a DataFrame as a polished .xlsx (auto-sized columns, bold header
    row with blue fill, frozen header). Returns the file bytes ready for
    st.download_button. Embedded newlines/tabs in string cells are collapsed
    to single spaces so rows don't wrap to crazy heights in Excel.
    """
    import io
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    ws.title = sheet_name[:31]  # Excel sheet name limit

    headers = [str(c) for c in df.columns]
    header_fill = PatternFill("solid", fgColor="2563EB")
    header_font = Font(bold=True, color="FFFFFF")
    header_align = Alignment(horizontal="left", vertical="center")

    for col_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = header_align

    # Track max content width per column for auto-sizing.
    col_widths = [len(h) for h in headers]

    body_align = Alignment(horizontal="left", vertical="center", wrap_text=False)
    for row_idx, row in enumerate(df.itertuples(index=False), start=2):
        for col_idx, val in enumerate(row, start=1):
            if val is None:
                clean = ""
            elif isinstance(val, str):
                clean = val.replace("\r", " ").replace("\n", " ").replace("\t", " ").strip()
            elif isinstance(val, float):
                # Trim trailing zeros so 0.87 doesn't display as 0.8700000000001
                clean = round(val, 4) if val != int(val) else int(val)
            else:
                clean = val
            cell = ws.cell(row=row_idx, column=col_idx, value=clean)
            cell.alignment = body_align
            try:
                col_widths[col_idx - 1] = max(col_widths[col_idx - 1], len(str(clean)))
            except Exception:
                pass

    # Auto-fit column widths, capped at 60 chars to keep things sane.
    for i, w in enumerate(col_widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = min(max(w + 2, 10), 60)

    ws.freeze_panes = "A2"  # Header row stays visible while scrolling.
    ws.row_dimensions[1].height = 22

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


_XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def main():
    st.set_page_config(page_title="Solo Owner Leads", page_icon="📞", layout="wide")
    style_metric_cards()
    _inject_saas_theme()

    # --- Lead database ---
    from leads_db import init_db, upsert_leads, update_lead_tracking, get_all_leads, get_lead_stats
    if "db_conn" not in st.session_state:
        _db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "leads.db")
        st.session_state.db_conn = init_db(_db_path)

    # --- Hero header ---
    st.markdown(
        "<div class='solo-hero solo-fade-in'>"
        "<div class='solo-hero-inner'>"
        "<div class='solo-hero-badge'>LEAD FINDER</div>"
        "<h1 class='solo-hero-title'>Solo Owner Leads</h1>"
        "<p class='solo-hero-subtitle'>Find cold-callable solo-owned local businesses from Google Maps reviews.</p>"
        "<div class='solo-hero-chips'>"
        "<span class='solo-chip'>Google Maps</span>"
        "<span class='solo-chip'>AI Classification</span>"
        "<span class='solo-chip'>DataForSEO</span>"
        "</div>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    # Sidebar
    with st.sidebar:
        # --- Branding ---
        st.markdown(
            "<div class='solo-sidebar-brand'>"
            "<span class='solo-sidebar-logo'>S</span>"
            "<span class='solo-sidebar-name'>Solo Leads</span>"
            "</div>",
            unsafe_allow_html=True,
        )

        # --- Search section ---
        st.markdown("<div class='solo-sidebar-section-label'>SEARCH</div>", unsafe_allow_html=True)
        city = st.text_input("City", value="Dallas", key="city")
        resolved_location = _resolve_city_to_dataforseo_location(city)
        niche = st.text_input("Business type / Niche", value="plumber", key="niche")
        target_leads = st.slider(
            "Target qualified leads",
            min_value=1,
            max_value=50,
            value=5,
            help="Stop early once this many call-ready leads are found.",
        )
        max_pages = st.slider(
            "Max result pages",
            min_value=1,
            max_value=100,
            value=10,
            key="max_pages",
            help="Each page is ~10 Google Maps results. Higher = more coverage but more API credits.",
        )

        # --- Data source section ---
        st.markdown("<div class='solo-sidebar-section-label'>DATA SOURCE</div>", unsafe_allow_html=True)
        st.text_input(
            "Location (auto)",
            value=resolved_location,
            disabled=True,
            help="Auto-resolved from City via OpenStreetMap. Visible for verification.",
        )
        dataforseo_location_name = resolved_location
        reviews_depth = 10
        reviews_priority = 2

        # --- Action ---
        st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)
        start_clicked = st.button("Start Scraping", type="primary", use_container_width=True)
        scrape_all_clicked = False

        # --- Display options ---
        st.markdown("<div class='solo-sidebar-section-label'>DISPLAY</div>", unsafe_allow_html=True)
        show_phone_numbers = st.checkbox(
            "Show phone numbers",
            value=False,
            help="Display the actual phone number in the table instead of a Call link. The dialer is not triggered; only the website opens when you click on a row.",
            key="show_phone_numbers",
        )

        # --- Database stats ---
        st.markdown("<div class='solo-sidebar-section-label'>DATABASE</div>", unsafe_allow_html=True)
        _stats = get_lead_stats(st.session_state.db_conn)
        st.markdown(
            f"<div style='font-size:0.8rem; color:#6B7280; line-height:1.8;'>"
            f"<span style='color:#374151;'>{_stats['total']}</span> total leads<br>"
            f"<span style='color:#374151;'>{_stats['qualified']}</span> qualified<br>"
            f"<span style='color:#374151;'>{_stats['called']}</span> contacted<br>"
            f"<span style='color:#2563EB;'>{_stats['interested']}</span> interested"
            f"</div>",
            unsafe_allow_html=True,
        )
        show_history = st.button("View All Saved Leads", use_container_width=True)

    # Session state for results
    if "leads_df" not in st.session_state:
        st.session_state.leads_df = None
    if "scraping_done" not in st.session_state:
        st.session_state.scraping_done = False
    if "last_error" not in st.session_state:
        st.session_state.last_error = None
    if "show_history" not in st.session_state:
        st.session_state.show_history = False

    if show_history:
        st.session_state.show_history = True
    if st.session_state.show_history and not start_clicked and not scrape_all_clicked:
        _all_leads = get_all_leads(st.session_state.db_conn)
        if not _all_leads:
            st.markdown(
                "<div class='solo-empty-state'>"
                "<div class='solo-empty-icon'>&#x1f4c2;</div>"
                "<div class='solo-empty-title'>No saved leads yet</div>"
                "<div class='solo-empty-desc'>Run a search to start building your lead database.</div>"
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='solo-section-header'>"
                "<span class='solo-section-title'>All Saved Leads</span>"
                "</div>",
                unsafe_allow_html=True,
            )
            _hist_df = pd.DataFrame(_all_leads)

            # KPI row
            _hcol1, _hcol2, _hcol3, _hcol4 = st.columns(4)
            with _hcol1:
                st.metric("Total Leads", len(_all_leads))
            with _hcol2:
                st.metric("Qualified", sum(1 for r in _all_leads if r.get("solo") and float(r.get("confidence_score", 0)) > 0.7))
            with _hcol3:
                st.metric("Contacted", sum(1 for r in _all_leads if r.get("status", "New") != "New"))
            with _hcol4:
                st.metric("Interested", sum(1 for r in _all_leads if r.get("status") == "Interested"))

            # Build history display DataFrame — filter to qualified leads only
            # (matches the main Results table: solo + confidence >= MIN_CONFIDENCE
            # + valid owner). KPIs above and the CSV download still cover every
            # row in the DB.
            _hist_leads = []
            _hist_ids = []
            _hist_old_status = []
            _hist_source_rows = []
            _hist_tel_web = {}
            for _r in _all_leads:
                if not is_qualified_lead_row(_r):
                    continue
                _hid = int(_r.get("id") or 0)
                if not _hid:
                    continue
                _hphone_raw = _normalize_phone_display(str(_r.get("phone") or ""))
                _hdigits = "".join(ch for ch in _hphone_raw if ch.isdigit())
                if len(_hdigits) == 10:
                    _hdigits = "1" + _hdigits
                _htel_base = f"tel:+{_hdigits}" if _hdigits else ""
                _hsite = _normalize_website(str(_r.get("website") or ""))
                _hphone_cell = _fmt_phone_us(_hphone_raw) if show_phone_numbers else _htel_base
                if _htel_base and _hsite and not show_phone_numbers:
                    _hist_tel_web[_htel_base] = _hsite
                _hmaps = _maps_url_for(_r)
                _hstatus = str(_r.get("status") or "New")
                _hist_leads.append({
                    "Lead": _lead_label(_r),
                    "owner_name": str(_r.get("owner_name") or ""),
                    "maps": _hmaps,
                    "phone": _hphone_cell,
                    "website": _hsite,
                    "confidence_score": float(_r.get("confidence_score") or 0),
                    "num_reviews": int(_r.get("num_reviews") or 0),
                    "search_city": str(_r.get("search_city") or ""),
                    "search_niche": str(_r.get("search_niche") or ""),
                    "Called?": _hstatus != "New",
                    "Show ▼": False,
                    "_db_id": _hid,
                })
                _hist_ids.append(_hid)
                _hist_old_status.append(_hstatus)
                _hist_source_rows.append(_r)

            if not show_phone_numbers:
                _inject_tel_patch(_hist_tel_web)

            _phone_col_cfg = (
                st.column_config.TextColumn("Phone")
                if show_phone_numbers
                else st.column_config.LinkColumn("Phone", display_text="Call")
            )
            # Stash everything the fragment needs in session_state so it can
            # rerun in isolation without re-executing the whole page.
            st.session_state["_hist_ids_map"] = list(_hist_ids)
            st.session_state["_hist_source_rows"] = list(_hist_source_rows)
            st.session_state["_hist_phone_col_cfg"] = _phone_col_cfg

            _hist_signature = tuple((row["_db_id"], row["Called?"]) for row in _hist_leads)
            if (
                "_hist_df_cache" not in st.session_state
                or st.session_state.get("_hist_df_sig") != _hist_signature
            ):
                st.session_state["_hist_df_cache"] = (
                    pd.DataFrame(_hist_leads).drop(columns=["_db_id"], errors="ignore")
                )
                st.session_state["_hist_df_sig"] = _hist_signature

            @st.fragment
            def _render_history_table():
                ids_map = st.session_state.get("_hist_ids_map") or []
                src_rows = st.session_state.get("_hist_source_rows") or []
                phone_cfg = st.session_state.get("_hist_phone_col_cfg")
                df = st.session_state.get("_hist_df_cache")

                def _on_history_edit():
                    diff = st.session_state.get("history_editor", {}) or {}
                    edits = diff.get("edited_rows", {}) if isinstance(diff, dict) else {}
                    for idx, changes in edits.items():
                        if "Called?" not in changes:
                            continue
                        try:
                            i = int(idx)
                        except (TypeError, ValueError):
                            continue
                        if i < 0 or i >= len(ids_map):
                            continue
                        dbid = ids_map[i]
                        if not dbid:
                            continue
                        new_status = "Called" if bool(changes["Called?"]) else "New"
                        try:
                            update_lead_tracking(st.session_state.db_conn, dbid, new_status, "")
                        except Exception:
                            pass

                edited = st.data_editor(
                    df,
                    use_container_width=True,
                    height=400,
                    num_rows="fixed",
                    disabled=["Lead", "owner_name", "maps", "phone", "website", "confidence_score", "num_reviews",
                              "search_city", "search_niche"],
                    column_config={
                        "Lead": st.column_config.TextColumn("Lead"),
                        "owner_name": st.column_config.TextColumn("Owner"),
                        "maps": st.column_config.LinkColumn("Maps", display_text="📍 Open"),
                        "phone": phone_cfg,
                        "website": st.column_config.LinkColumn("Website", display_text="Open"),
                        "confidence_score": st.column_config.NumberColumn("Confidence", format="%.2f"),
                        "num_reviews": st.column_config.NumberColumn("Reviews"),
                        "search_city": st.column_config.TextColumn("City"),
                        "search_niche": st.column_config.TextColumn("Niche"),
                        "Called?": st.column_config.CheckboxColumn(
                            "Called?",
                            default=False,
                            help="Tick after you've called this lead.",
                        ),
                        "Show ▼": st.column_config.CheckboxColumn("Show ▼", default=False),
                    },
                    key="history_editor",
                    on_change=_on_history_edit,
                )

                if edited is not None:
                    for _hi in range(len(edited)):
                        if bool(edited.iloc[_hi].get("Show ▼", False)):
                            _src = src_rows[_hi]
                            _render_open_details_block(
                                _src,
                                city_for_location=str(_src.get("search_city") or ""),
                                niche_for_industry=str(_src.get("search_niche") or ""),
                            )

            _render_history_table()

            # Download qualified leads only (same filter as the displayed table)
            _qual_rows = [r for r in _all_leads if is_qualified_lead_row(r)]
            _dl_df = pd.DataFrame(_qual_rows)[
                ["business_name", "address", "phone", "website", "owner_name",
                 "confidence_score", "num_reviews", "search_city", "search_niche",
                 "status", "notes", "last_called"]
            ].copy() if _qual_rows else pd.DataFrame()
            st.download_button(
                label=f"Download Qualified Leads ({len(_dl_df)})",
                data=_df_to_xlsx_bytes(_dl_df, sheet_name="Qualified Leads") if not _dl_df.empty else b"",
                file_name="qualified_leads.xlsx",
                mime=_XLSX_MIME,
                use_container_width=True,
                disabled=_dl_df.empty,
            )

            if st.button("Back to Lead Finder"):
                st.session_state.show_history = False
                st.rerun()
        return

    def get_reject_reason_ui(row: dict) -> str:
        owner = str(row.get("owner_name") or "").strip().lower()
        conf = float(row.get("confidence_score") or 0)
        if not bool(row.get("solo")):
            return "Not marked solo by owner detection"
        if owner in ("", "unknown", "none", "null"):
            return "No valid owner name found"
        if conf < MIN_CONFIDENCE:
            return f"Confidence below threshold ({conf:.2f} < {MIN_CONFIDENCE:.2f})"
        return "Qualified lead"

    if start_clicked or scrape_all_clicked:
        st.session_state.last_error = None
        st.session_state.show_history = False
        # Run scraper on MAIN THREAD — DataForSEO HTTP calls are blocking, run them on the main thread.
        progress_placeholder = st.empty()
        status_placeholder = st.empty()
        table_placeholder = st.empty()

        progress_placeholder.progress(0, text="Starting...")
        status_placeholder.info("Scraping — keep this tab open. ETA depends on Max result pages and target leads.")

        def set_progress(pct, msg=None):
            progress_placeholder.progress(min(1.0, max(0.0, pct)), text=msg)

        def set_status(msg):
            status_placeholder.info(msg)

        try:
            # Each "page" ~= 10 Google Maps results in DataForSEO terms (capped at 700, the API max).
            maps_depth_used = min(int(max_pages) * 10, 700)
            target_leads_used = int(target_leads)
            # Assume ~10% of scanned businesses qualify; cap by maps_depth so we don't ask for more
            # businesses than the maps search returned. This bounds Gemini token spend.
            effective_max = min(max(target_leads * 10, target_leads + 5), maps_depth_used)
            rows = scrape_dataforseo(
                city=city,
                niche=niche,
                max_businesses=effective_max,
                maps_depth=maps_depth_used,
                progress_callback=set_progress,
                status_callback=set_status,
                dataforseo_location_name=dataforseo_location_name,
                reviews_depth=int(reviews_depth),
                reviews_priority=int(reviews_priority),
                target_leads=target_leads_used,
            )

            if not rows:
                status_placeholder.warning("No businesses were scraped. Try a different city/niche or check your connection.")
                st.session_state.leads_df = None
                st.session_state.raw_rows = []
                st.session_state.scraping_done = True
            else:
                qualified_rows = [r for r in rows if is_qualified_lead_row(r)]
                display_cols = ["business_name", "phone", "website", "owner_name", "confidence_score", "num_reviews"]
                st.session_state.raw_rows = list(rows)
                st.session_state.scraping_done = True
                # Save to DB (adds _db_id, _db_status, etc. to each row dict)
                new_count, updated_count = upsert_leads(st.session_state.db_conn, rows, city, niche)
                if not qualified_rows:
                    progress_placeholder.empty()
                    df_all = pd.DataFrame(rows)
                    for c in display_cols:
                        if c not in df_all.columns:
                            df_all[c] = ""
                    df_all["confidence_score"] = pd.to_numeric(df_all.get("confidence_score"), errors="coerce").fillna(0).round(2)
                    df_all["reject_reason"] = [get_reject_reason_ui(r) for r in rows]
                    df_all["source"] = [str((r.get("_debug", {}) or {}).get("source") or "") for r in rows]
                    df_all = df_all[display_cols + ["reject_reason", "source"]]
                    st.session_state.leads_df = df_all.copy()
                    st.session_state.showing_all_results = True
                    status_placeholder.warning(
                        "Scraping complete, but no leads met confidence criteria. "
                        "Showing all results below. Tip: try a different city/niche or raise "
                        "Target qualified leads to widen the candidate pool."
                    )
                    table_placeholder.empty()
                    # Fall through and render results section below
                else:
                    df = pd.DataFrame(qualified_rows)
                    for c in display_cols:
                        if c not in df.columns:
                            df[c] = ""
                    df = df[display_cols]
                    df["confidence_score"] = pd.to_numeric(df["confidence_score"], errors="coerce").fillna(0).round(2)
                    st.session_state.leads_df = df.copy()
                    st.session_state.showing_all_results = False
                    # Clear placeholders so only the results section below is shown (avoids duplicate table)
                    progress_placeholder.empty()
                    _db_msg = f" ({new_count} new, {updated_count} updated)" if updated_count else ""
                    status_placeholder.success(
                        f"Done! Found {len(df)} qualified leads{'' if scrape_all_clicked else f' (target was {target_leads})'}.{_db_msg} Saved to database."
                    )
                    table_placeholder.empty()
                # Do NOT rerun: fall through and render results section below

        except Exception as e:
            status_placeholder.error(f"Something went wrong: {str(e)}")
            st.session_state.last_error = traceback.format_exc()
            with st.expander("Error details (click to expand)", expanded=True):
                st.code(st.session_state.last_error)
            st.session_state.leads_df = None
            st.session_state.scraping_done = False

    if st.session_state.last_error:
        st.error("Last run failed. See details below.")
        with st.expander("Last error details", expanded=False):
            st.code(st.session_state.last_error)

    # After run: show table and download
    if st.session_state.leads_df is not None:
        df = st.session_state.leads_df
        raw_rows = st.session_state.get("raw_rows", [])
        showing_all = bool(st.session_state.get("showing_all_results", False))

        total_biz = len(raw_rows) if raw_rows else len(df)
        solo_count = sum(1 for r in raw_rows if is_qualified_lead_row(r))
        hit_rate = f"{(solo_count / total_biz * 100):.0f}%" if total_biz else "0%"

        # --- KPI strip ---
        st.markdown("<div class='solo-kpi-strip'>", unsafe_allow_html=True)
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Businesses Scanned", total_biz)
        with col2:
            st.metric("Qualified Leads", solo_count)
        with col3:
            st.metric("Hit Rate", hit_rate)
        with col4:
            st.metric("Confidence Threshold", f"{MIN_CONFIDENCE*100:.0f}%")
        st.markdown("</div>", unsafe_allow_html=True)

        # --- Results table ---
        st.markdown(
            "<div class='solo-section-header'>"
            "<span class='solo-section-title'>Results</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        # Build Results display DataFrame
        from leads_db import _extract_place_id as _epid
        _res_leads = []
        _res_ids = []
        _res_old_status = []
        _res_source_rows = []
        _res_tel_web = {}
        for r in raw_rows:
            if not is_qualified_lead_row(r):
                continue
            _rid = int(r.get("_db_id") or 0)
            if not _rid:
                continue
            _rphone_raw = _normalize_phone_display(str(r.get("phone") or ""))
            _rdigits = "".join(ch for ch in _rphone_raw if ch.isdigit())
            if len(_rdigits) == 10:
                _rdigits = "1" + _rdigits
            _rtel_base = f"tel:+{_rdigits}" if _rdigits else ""
            _rsite = _normalize_website(str(r.get("website") or ""))
            _rphone_cell = _fmt_phone_us(_rphone_raw) if show_phone_numbers else _rtel_base
            if _rtel_base and _rsite and not show_phone_numbers:
                _res_tel_web[_rtel_base] = _rsite
            _rmaps = _maps_url_for({
                "place_id": _epid(r),
                "business_name": r.get("business_name", ""),
                "address": r.get("address", ""),
            })
            _rstatus = str(r.get("_db_status") or "New")
            _res_leads.append({
                "Lead": _lead_label(r),
                "owner_name": str(r.get("owner_name") or ""),
                "maps": _rmaps,
                "phone": _rphone_cell,
                "website": _rsite,
                "confidence_score": float(r.get("confidence_score") or 0),
                "num_reviews": int(r.get("num_reviews") or 0),
                "Called?": _rstatus != "New",
                "Show ▼": False,
                "_db_id": _rid,
            })
            _res_ids.append(_rid)
            _res_old_status.append(_rstatus)
            _res_source_rows.append(r)

        if not show_phone_numbers:
            _inject_tel_patch(_res_tel_web)

        _res_phone_col_cfg = (
            st.column_config.TextColumn("Phone")
            if show_phone_numbers
            else st.column_config.LinkColumn("Phone", display_text="Call")
        )
        st.session_state["_res_ids_map"] = list(_res_ids)
        st.session_state["_res_source_rows"] = list(_res_source_rows)
        st.session_state["_res_phone_col_cfg"] = _res_phone_col_cfg
        st.session_state["_res_city"] = city
        st.session_state["_res_niche"] = niche

        _res_signature = tuple((row["_db_id"], row["Called?"]) for row in _res_leads)
        if (
            "_res_df_cache" not in st.session_state
            or st.session_state.get("_res_df_sig") != _res_signature
        ):
            st.session_state["_res_df_cache"] = (
                pd.DataFrame(_res_leads).drop(columns=["_db_id"], errors="ignore")
            )
            st.session_state["_res_df_sig"] = _res_signature

        @st.fragment
        def _render_results_table():
            ids_map = st.session_state.get("_res_ids_map") or []
            src_rows = st.session_state.get("_res_source_rows") or []
            phone_cfg = st.session_state.get("_res_phone_col_cfg")
            df = st.session_state.get("_res_df_cache")
            _city = st.session_state.get("_res_city", "")
            _niche = st.session_state.get("_res_niche", "")

            def _on_results_edit():
                diff = st.session_state.get("leads_editor", {}) or {}
                edits = diff.get("edited_rows", {}) if isinstance(diff, dict) else {}
                raw = st.session_state.get("raw_rows") or []
                for idx, changes in edits.items():
                    if "Called?" not in changes:
                        continue
                    try:
                        i = int(idx)
                    except (TypeError, ValueError):
                        continue
                    if i < 0 or i >= len(ids_map):
                        continue
                    dbid = ids_map[i]
                    if not dbid:
                        continue
                    new_status = "Called" if bool(changes["Called?"]) else "New"
                    try:
                        update_lead_tracking(st.session_state.db_conn, dbid, new_status, "")
                    except Exception:
                        pass
                    for _rr in raw:
                        if int(_rr.get("_db_id") or 0) == dbid:
                            _rr["_db_status"] = new_status
                            break

            edited = st.data_editor(
                df,
                use_container_width=True,
                height=650,
                num_rows="fixed",
                disabled=["Lead", "owner_name", "maps", "phone", "website", "confidence_score", "num_reviews"],
                column_config={
                    "Lead": st.column_config.TextColumn("Lead"),
                    "owner_name": st.column_config.TextColumn("Owner"),
                    "maps": st.column_config.LinkColumn("Maps", display_text="📍 Open"),
                    "phone": phone_cfg,
                    "website": st.column_config.LinkColumn("Website", display_text="Open"),
                    "confidence_score": st.column_config.NumberColumn("Confidence", format="%.2f"),
                    "num_reviews": st.column_config.NumberColumn("Reviews"),
                    "Called?": st.column_config.CheckboxColumn(
                        "Called?",
                        default=False,
                        help="Tick after you've called this lead.",
                    ),
                    "Show ▼": st.column_config.CheckboxColumn("Show ▼", default=False),
                },
                key="leads_editor",
                on_change=_on_results_edit,
            )

            if edited is not None:
                for _ri in range(len(edited)):
                    if bool(edited.iloc[_ri].get("Show ▼", False)):
                        _rsrc = src_rows[_ri]
                        _render_open_details_block(
                            _rsrc,
                            city_for_location=_city,
                            niche_for_industry=_niche,
                        )

        _render_results_table()

        # --- Downloads ---
        solo_rows = [r for r in raw_rows if is_qualified_lead_row(r)]
        solo_df = pd.DataFrame(solo_rows) if solo_rows else pd.DataFrame()

        dl_col1, dl_col2 = st.columns(2)
        if showing_all:
            all_rows_df = pd.DataFrame(raw_rows) if raw_rows else df.copy()
            with dl_col1:
                st.download_button(
                    label=f"Download All Results ({len(all_rows_df)})",
                    data=_df_to_xlsx_bytes(all_rows_df, sheet_name="All Results"),
                    file_name=f"all_results_{city}_{niche}.xlsx",
                    mime=_XLSX_MIME,
                    use_container_width=True,
                )

        if not solo_df.empty:
            cols = ["business_name", "address", "phone", "website", "owner_name", "confidence_score", "num_reviews"]
            for c in cols:
                if c not in solo_df.columns:
                    solo_df[c] = ""
            solo_df = solo_df[cols]
            solo_count = len(solo_df)
            with dl_col2:
                st.download_button(
                    label=f"Download Solo Owners ({solo_count} leads)",
                    data=_df_to_xlsx_bytes(solo_df, sheet_name="Solo Owners"),
                    file_name=f"solo_owners_{city}_{niche}.xlsx",
                    mime=_XLSX_MIME,
                    type="primary",
                    use_container_width=True,
                )
        else:
            st.info("No businesses met the solo-owner filter. Adjust filters or try more results.")

    elif st.session_state.scraping_done and st.session_state.leads_df is None:
        st.markdown(
            "<div class='solo-empty-state'>"
            "<div class='solo-empty-icon'>0</div>"
            "<div class='solo-empty-title'>No results found</div>"
            "<div class='solo-empty-desc'>Try a different city or niche, or adjust your filters in the sidebar.</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    else:
        st.markdown(
            "<div class='solo-empty-state'>"
            "<div class='solo-empty-icon'>&#x2192;</div>"
            "<div class='solo-empty-title'>Ready to find leads</div>"
            "<div class='solo-empty-desc'>Choose a city and niche in the sidebar, then click <strong>Start Scraping</strong> to begin.</div>"
            "</div>",
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
