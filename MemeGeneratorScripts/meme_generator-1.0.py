
# app.py (SoakinGarri Meme Generator - SQL ER + Expectation Overlay Only)
# Updated: Hard Opposite Rule + Expectation^Context + Reality^Context enforcement

import os, re, json, time, base64, random, hashlib, subprocess, sys
from typing import Dict, Any, List, Optional, Tuple

from fastapi import FastAPI, HTTPException, Query, Body
from fastapi.responses import FileResponse

# Database layer (Postgres via SQLAlchemy); db.py sits next to this file
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:
    Image = None

# =========================
# CONFIG
# =========================

SOAKINGARRI_BASE = os.getenv("SoakinGarri")
BASE_DIR = os.path.abspath(SOAKINGARRI_BASE) if SOAKINGARRI_BASE else os.path.abspath(os.path.dirname(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
MEME_TEXT_DIR = os.path.join(DATA_DIR, "meme_texts")
CONTEXTS_DIR = os.path.join(DATA_DIR, "contexts")
MANIFEST_PATH = os.path.join(DATA_DIR, "contexts_manifest.json")

# Database connection is set by SOAKINGARRI_DATABASE_URL (see db.py)
ER_TABLE = os.getenv("SOAKINGARRI_ER_TABLE", "expectation_reality")

MEDIA_CATALOG_PATH = os.path.join(DATA_DIR, "media_catalog.json")
PUBLISHED_DIR = os.path.join(DATA_DIR, "published_assets")
os.makedirs(PUBLISHED_DIR, exist_ok=True)

# =========================
# TEXT GENERATION MODE
# =========================
# as_is  = use ER expectation text (current behavior)
# llm    = use SoakinGarri LLM (future)
SOAKINGARRI_TEXTGEN_MODE = os.getenv("SOAKINGARRI_TEXTGEN_MODE", "as_is").lower()

DEFAULT_FEED_MODE = os.getenv("SOAKINGARRI_FEED_MODE", "newest")  # newest | trending

# Expectation overlay settings (images)
FONT_PATH = os.getenv("SOAKINGARRI_FONT_PATH", os.path.join(DATA_DIR, "assets", "fonts", "Impact.ttf"))
FONT_SIZE = int(os.getenv("SOAKINGARRI_FONT_SIZE", "64"))
TEXT_MARGIN = int(os.getenv("SOAKINGARRI_TEXT_MARGIN", "40"))

# Expectation overlay settings (videos via ffmpeg drawtext)
FFMPEG_FONTFILE = os.getenv("SOAKINGARRI_FFMPEG_FONTFILE", FONT_PATH)

# HARD OPPOSITE RULE enforcement strength
MAX_ER_PICK_TRIES = int(os.getenv("SOAKINGARRI_MAX_ER_PICK_TRIES", "50"))

# matches Context00001 etc
ID_RE = re.compile(r"^Context(\d{5})$")

# =========================
# TAG NORMALIZATION (must match extractor)
# =========================

KEY_ALIASES = {"heirachy": "hierarchy"}
PLACE_BOOLEAN_KEYS = ["mall", "party", "restaurant", "in_the_club"]

def normalize_tags(tags: Dict[str, Any]) -> Dict[str, List[str]]:
    """
    Turn raw job or context tags into the catalog format.

    Every value becomes a list of strings. Keys in ``KEY_ALIASES`` are renamed.
    ``None`` values are dropped. The boolean place keys (mall, party, restaurant,
    in_the_club) are removed, and a "yes" value adds the matching place.

    Args:
        tags: Raw tags as a dictionary. ``None`` or an empty dict gives an empty dict.

    Returns:
        A dictionary of ``str -> list of str``. The ``place`` key holds a sorted list.

    Example:
        >>> normalize_tags({"heirachy": "wide", "mall": "yes", "vibe": None})
        {'hierarchy': ['wide'], 'place': ['mall']}
        >>> normalize_tags({"city": ["Lagos", 2]})
        {'city': ['Lagos', '2']}
    """
    out: Dict[str, List[str]] = {}
    for k, v in (tags or {}).items():
        k2 = KEY_ALIASES.get(k, k)
        if v is None:
            continue
        if isinstance(v, list):
            out[k2] = [str(x) for x in v]
        else:
            out[k2] = [str(v)]

    places = set(out.get("place", []))
    for k in PLACE_BOOLEAN_KEYS:
        k2 = KEY_ALIASES.get(k, k)
        if k2 in out:
            val = (out[k2][0] if out[k2] else "").lower()
            if val == "yes":
                places.add("club" if k2 == "in_the_club" else k2)
            out.pop(k2, None)
    if places:
        out["place"] = sorted(list(places))
    return out

# =========================
# POLARITY + OPPOSITE (HARD RULE)
# =========================

POSITIVE_HINTS = {
    "success", "win", "rich", "love", "peace", "calm", "easy", "smooth", "stable",
    "answer", "fix", "goal", "approved", "promotion", "perfect", "clean", "sorted",
    "under control", "nailed it", "all good", "finally"
}
NEGATIVE_HINTS = {
    "complicated", "hidden costs", "pressures", "struggle", "problem", "worse", "stress",
    "fatigue", "frustration", "disillusionment", "resignation", "fail", "chaos", "mess",
    "broke", "rejected", "late", "panic", "pain", "disaster", "crash", "stuck",
    "not", "nope", "never", "nothing works", "ruined"
}

def polarity(text: str) -> str:
    """
    Classify a piece of text as positive, negative, or neutral.

    Counts the POSITIVE_HINTS and NEGATIVE_HINTS phrases found in the lowercased
    text. The side with more hits wins. A tie gives "neutral".

    Args:
        text: The text to classify. ``None`` is treated as an empty string.

    Returns:
        ``"positive"``, ``"negative"``, or ``"neutral"``.

    Example:
        >>> polarity("everything will work perfectly")
        'positive'
        >>> polarity("the chaos and panic continued")
        'negative'
    """
    t = (text or "").lower()
    pos = sum(1 for w in POSITIVE_HINTS if w in t)
    neg = sum(1 for w in NEGATIVE_HINTS if w in t)
    if pos > neg:
        return "positive"
    if neg > pos:
        return "negative"
    return "neutral"

def opposite_polarity(p: str) -> Optional[str]:
    """
    Return the opposite of a polarity label.

    Args:
        p: ``"positive"``, ``"negative"``, or ``"neutral"``.

    Returns:
        ``"negative"`` for ``"positive"``, ``"positive"`` for ``"negative"``, and
        ``None`` for anything else, because neutral has no reliable opposite.

    Example:
        >>> opposite_polarity("positive")
        'negative'
        >>> opposite_polarity("neutral") is None
        True
    """
    if p == "positive":
        return "negative"
    if p == "negative":
        return "positive"
    return None  # neutral can't be "opposite" reliably

def opposite_ok(expectation_text: str, reality_text: str) -> bool:
    """
    HARD RULE: Expectation must always be opposite to Reality.

    Neutral text is never accepted, because the opposition cannot be guaranteed.

    Args:
        expectation_text: The expectation sentence.
        reality_text: The reality sentence.

    Returns:
        ``True`` only when both sentences have a non-neutral polarity and the
        polarities differ.

    Example:
        >>> opposite_ok("everything will be easy", "the bills came late")
        True
        >>> opposite_ok("it will be easy", "a clean win today")
        False
    """
    pe = polarity(expectation_text)
    pr = polarity(reality_text)
    if pe == "neutral" or pr == "neutral":
        return False
    return pe != pr

# =========================
# MEME TEXT GENERATOR (Expectation^Context) + MODE SWITCH
# =========================

TEMPLATES_POSITIVE = [
    "THIS WILL BE EASY.",
    "TODAY WILL GO SMOOTHLY.",
    "I’VE GOT THIS UNDER CONTROL.",
    "CLEAN WIN. NO STRESS.",
    "EVERYTHING WILL WORK PERFECTLY."
]

def expectation_pow_context(C: Dict[str, Any], expectation: str) -> str:
    """
    Build a MemeText of the form Expectation^Context.

    Adds one short cue (city, then place, then workplace) in front of the
    expectation, if the result stays within 110 characters.

    Args:
        C: The context dictionary from the contexts shard.
        expectation: The expectation text. An empty value becomes "EXPECTATION".

    Returns:
        The expectation, with a cue prefix when one fits.

    Example:
        >>> expectation_pow_context({"city": "Lagos"}, "everything will be easy")
        'Lagos: everything will be easy'
        >>> expectation_pow_context({}, "")
        'EXPECTATION'
    """
    exp = (expectation or "").strip()
    if not exp:
        exp = "EXPECTATION"

    cue = None
    if C.get("city"):
        cue = str(C["city"])
    elif C.get("place"):
        cue = str(C["place"])
    elif C.get("workplace"):
        cue = str(C["workplace"])

    if cue:
        candidate = f"{cue}: {exp}"
        if len(candidate) <= 110:
            return candidate
    return exp

def generate_expectation_as_is(C: Dict[str, Any], er: Dict[str, Any]) -> str:
    """
    Current mode: take the expectation from the ER row, then shape it with the context.

    If the result is neutral, a random positive template is used instead, so the
    expectation can always be opposed to the reality.

    Args:
        C: The context dictionary.
        er: An Expectation/Reality row with an ``expectation`` key.

    Returns:
        The final expectation text.

    Example:
        >>> generate_expectation_as_is({"city": "Lagos"}, {"expectation": "everything will be easy"})
        'Lagos: everything will be easy'
        >>> generate_expectation_as_is({"city": "Lagos"}, {"expectation": "the bills came late"})
        'Lagos: the bills came late'
    """
    raw = (er.get("expectation") or "").strip()
    exp = expectation_pow_context(C, raw)

    # Hard rule support: expectation must be opposable (non-neutral)
    if polarity(exp) == "neutral":
        exp = expectation_pow_context(C, random.choice(TEMPLATES_POSITIVE))

    return exp

def generate_expectation_llm(C: Dict[str, Any], er: Dict[str, Any]) -> str:
    """
    Future mode: an LLM will write a fresh Expectation^Context.

    For now this is a placeholder that picks one of TEMPLATES_POSITIVE at random,
    so the app still runs. Replace the body with the LLM call when it is ready.

    Args:
        C: The context dictionary.
        er: The Expectation/Reality row. Not used yet.

    Returns:
        The expectation text.

    Example:
        >>> text = generate_expectation_llm({}, {})
        >>> text in [expectation_pow_context({}, t) for t in TEMPLATES_POSITIVE]
        True
        >>> isinstance(generate_expectation_llm({"city": "Abuja"}, {}), str)
        True
    """
    # TODO: replace with SoakinGarri LLM call
    exp = expectation_pow_context(C, random.choice(TEMPLATES_POSITIVE))
    return exp

def generate_expectation(C: Dict[str, Any], er: Dict[str, Any]) -> str:
    """
    Mode switch: choose the expectation generator from SOAKINGARRI_TEXTGEN_MODE.

    ``llm`` uses :func:`generate_expectation_llm`. Any other value (the default
    ``as_is``) uses :func:`generate_expectation_as_is`.

    Args:
        C: The context dictionary.
        er: The Expectation/Reality row.

    Returns:
        The expectation text from the selected mode.

    Example:
        >>> generate_expectation({"city": "Lagos"}, {"expectation": "everything will be easy"})
        'Lagos: everything will be easy'
        >>> generate_expectation({}, {"expectation": "it will be easy"})
        'it will be easy'
    """
    if SOAKINGARRI_TEXTGEN_MODE == "llm":
        return generate_expectation_llm(C, er)
    return generate_expectation_as_is(C, er)

# =========================
# COVERAGE PROFILE (publish-easy, consistent with coverage_suggester)
# =========================

def coverage_keys_profile_1(draft_tags: Dict[str, List[str]]) -> List[str]:
    """
    Pick up to four tag keys to use when matching a draft to a media asset.

    Always starts with ``city`` and ``er_category``, then adds any of
    social_pressure, time_of_the_day, workplace, place, and role that the draft has.

    Args:
        draft_tags: The draft's tags, keyed by tag name.

    Returns:
        A list of at most four tag keys, in priority order.

    Example:
        >>> coverage_keys_profile_1({"city": ["Lagos"], "role": ["driver"]})
        ['city', 'er_category', 'role']
        >>> coverage_keys_profile_1({"place": ["mall"], "workplace": ["bank"],
        ...                          "social_pressure": ["x"], "role": ["y"]})
        ['city', 'er_category', 'social_pressure', 'workplace']
    """
    keys = ["city", "er_category"]
    candidates = ["social_pressure", "time_of_the_day", "workplace", "place", "role"]
    for k in candidates:
        if k in draft_tags:
            keys.append(k)
    return keys[:4]

def overlaps(a: List[str], b: List[str]) -> bool:
    """
    Tell whether two lists share at least one value.

    Args:
        a: The first list of values.
        b: The second list of values.

    Returns:
        ``True`` if the lists have a common value, otherwise ``False``.

    Example:
        >>> overlaps(["a", "b"], ["b"])
        True
        >>> overlaps(["a"], ["c"])
        False
    """
    return not set(a).isdisjoint(set(b))

def asset_matches(draft_tags: Dict[str, List[str]], asset_tags: Dict[str, List[str]], keys: List[str]) -> bool:
    """
    Tell whether a media asset covers every requested tag key.

    For each key, the asset must have that key, and its values must overlap the
    draft's values for that key.

    Args:
        draft_tags: The draft's tags.
        asset_tags: The asset's tags.
        keys: The tag keys that must match.

    Returns:
        ``True`` when every key matches, otherwise ``False``.

    Example:
        >>> asset_matches({"city": ["Lagos"]}, {"city": ["Lagos", "Abuja"]}, ["city"])
        True
        >>> asset_matches({"city": ["Lagos"]}, {"place": ["mall"]}, ["city"])
        False
    """
    for k in keys:
        if k not in asset_tags:
            return False
        if not overlaps(draft_tags.get(k, []), asset_tags.get(k, [])):
            return False
    return True

# =========================
# DB
# =========================

def db_init() -> None:
    """
    Create the SoakinGarri tables in Postgres, if they do not exist.

    Creates ``drafts``, ``published``, ``metrics`` and ``app_config``, and sets the
    default ``feed_mode`` in ``app_config``. Safe to run on every start-up.

    Example:
        >>> db_init()  # doctest: +SKIP
        >>> db.fetch_one("SELECT value FROM app_config WHERE key = 'feed_mode'")  # doctest: +SKIP
        {'value': 'newest'}
    """
    statements = [
        """
        CREATE TABLE IF NOT EXISTS drafts (
            draft_id TEXT PRIMARY KEY,
            context_id TEXT NOT NULL,
            er_id INTEGER NOT NULL,
            schema_key TEXT,
            expectation_text TEXT NOT NULL,
            reality_text TEXT NOT NULL,
            combo_text TEXT NOT NULL,
            tags_json TEXT NOT NULL,
            score DOUBLE PRECISION DEFAULT 0,
            created_at BIGINT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS published (
            meme_id TEXT PRIMARY KEY,
            draft_id TEXT NOT NULL,
            context_id TEXT NOT NULL,
            er_id INTEGER NOT NULL,
            expectation_text TEXT NOT NULL,
            reality_text TEXT NOT NULL,
            tags_json TEXT NOT NULL,
            asset_id TEXT NOT NULL,
            asset_kind TEXT NOT NULL,
            asset_path TEXT NOT NULL,
            published_at BIGINT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS metrics (
            meme_id TEXT PRIMARY KEY,
            views INTEGER DEFAULT 0,
            shares INTEGER DEFAULT 0,
            last_viewed_at BIGINT,
            last_shared_at BIGINT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS app_config (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """,
    ]
    for sql in statements:
        db.execute(sql)
    db.execute(
        "INSERT INTO app_config (key, value) VALUES (:k, :v) ON CONFLICT (key) DO NOTHING",
        {"k": "feed_mode", "v": DEFAULT_FEED_MODE},
    )

def ensure_er_table_exists() -> None:
    """
    Create the Expectation/Reality table (``ER_TABLE``) if it does not exist.

    The table is created empty. Import your ER rows before generating drafts.

    Example:
        >>> ensure_er_table_exists()  # doctest: +SKIP
        >>> db.fetch_one(f"SELECT COUNT(*) AS n FROM {ER_TABLE}")  # doctest: +SKIP
        {'n': 0}
    """
    db.execute(f"""
    CREATE TABLE IF NOT EXISTS {ER_TABLE} (
        id INTEGER PRIMARY KEY,
        category TEXT,
        theme TEXT,
        expectation TEXT,
        reality TEXT,
        emotion TEXT
    )
    """)

# =========================
# Context
# =========================

def load_json(path: str) -> Any:
    """
    Load and parse a JSON file.

    Args:
        path: Path to the JSON file.

    Returns:
        The parsed JSON value (usually a dict or a list).

    Raises:
        FileNotFoundError: If the file does not exist.

    Example:
        >>> load_json("data/contexts_manifest.json")  # doctest: +SKIP
        {'shards': [...]}
        >>> load_json("data/missing.json")  # doctest: +SKIP
        Traceback (most recent call last):
        FileNotFoundError: Missing JSON file: data/missing.json
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing JSON file: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_manifest() -> Dict[str, Any]:
    """
    Load the contexts manifest from ``MANIFEST_PATH``.

    Returns:
        The manifest dictionary, which lists the context shards.

    Raises:
        FileNotFoundError: If the manifest file is missing.

    Example:
        >>> manifest = load_manifest()  # doctest: +SKIP
        >>> [s["name"] for s in manifest["shards"]]  # doctest: +SKIP
        ['contexts_0001.json']
    """
    return load_json(MANIFEST_PATH)

def parse_ctx_id(ctx_id: str) -> int:
    """
    Read the number from a context ID such as ``Context00042``.

    Args:
        ctx_id: A context ID with the form ``Context`` followed by five digits.

    Returns:
        The integer part, for example 42.

    Raises:
        ValueError: If the ID does not match the expected form.

    Example:
        >>> parse_ctx_id("Context00042")
        42
        >>> parse_ctx_id("Context1")
        Traceback (most recent call last):
        ValueError: Invalid Context ID: Context1
    """
    m = ID_RE.match(ctx_id)
    if not m:
        raise ValueError(f"Invalid Context ID: {ctx_id}")
    return int(m.group(1))

def shard_for_id(ctx_id: str, manifest: Dict[str, Any]) -> str:
    """
    Find which shard holds a given context ID.

    Args:
        ctx_id: The context ID, for example ``Context00050``.
        manifest: The manifest dictionary with a ``shards`` list. Each shard has
            ``name``, ``start_id`` and ``end_id``.

    Returns:
        The shard's file name.

    Raises:
        KeyError: If the ID is outside every shard's range.

    Example:
        >>> m = {"shards": [{"name": "a.json", "start_id": "Context00001", "end_id": "Context00100"}]}
        >>> shard_for_id("Context00050", m)
        'a.json'
        >>> shard_for_id("Context00500", m)
        Traceback (most recent call last):
        KeyError: 'Context00500 not found in any shard range'
    """
    n = parse_ctx_id(ctx_id)
    for shard in manifest.get("shards", []):
        start = parse_ctx_id(shard["start_id"])
        end = parse_ctx_id(shard["end_id"])
        if start <= n <= end:
            return shard["name"]
    raise KeyError(f"{ctx_id} not found in any shard range")

def load_shard(shard_name: str) -> Dict[str, Any]:
    """
    Load one context shard file from ``CONTEXTS_DIR``.

    Args:
        shard_name: The shard's file name, for example ``contexts_0001.json``.

    Returns:
        A dictionary of context ID -> context fields.

    Raises:
        FileNotFoundError: If the shard file is missing.

    Example:
        >>> shard = load_shard("contexts_0001.json")  # doctest: +SKIP
        >>> list(shard)[:2]  # doctest: +SKIP
        ['Context00001', 'Context00002']
        >>> load_shard("missing.json")  # doctest: +SKIP
        Traceback (most recent call last):
        FileNotFoundError: Missing JSON file: .../missing.json
    """
    return load_json(os.path.join(CONTEXTS_DIR, shard_name))

def get_random_context(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """
    Pick a random context from a random shard.

    Args:
        manifest: The manifest dictionary with a ``shards`` list.

    Returns:
        A dictionary with the chosen ``id`` plus that context's fields.

    Example:
        >>> ctx = get_random_context(load_manifest())  # doctest: +SKIP
        >>> ctx["id"].startswith("Context")  # doctest: +SKIP
        True
        >>> sorted(get_random_context(load_manifest()))[0]  # doctest: +SKIP
        'city'
    """
    shards = manifest.get("shards", [])
    chosen = random.choice(shards)
    shard = load_shard(chosen["name"])
    ctx_id = random.choice(list(shard.keys()))
    out = {"id": ctx_id}
    out.update(shard[ctx_id])
    return out

def schema_key_from_context(C: Dict[str, Any]) -> str:
    """
    Build a schema key from the field names of a context.

    The key lists the sorted field names, skipping ``id``. The key is used to group
    drafts that share the same context shape.

    Args:
        C: The context dictionary.

    Returns:
        A key such as ``schema__city__role``, or ``schema__empty`` when there are no fields.

    Example:
        >>> schema_key_from_context({"id": "Context00001", "city": "Lagos", "role": "driver"})
        'schema__city__role'
        >>> schema_key_from_context({"id": "Context00001"})
        'schema__empty'
    """
    keys = sorted([k for k in C.keys() if k != "id"])
    return "schema__" + "__".join(keys) if keys else "schema__empty"

# =========================
# ER from SQL
# =========================

def pick_random_er_sql() -> Dict[str, Any]:
    """
    Return one random Expectation/Reality row from the database.

    Returns:
        A dictionary with ``id``, ``category``, ``theme``, ``expectation``,
        ``reality`` and ``emotion``.

    Raises:
        RuntimeError: If the ER table has no rows.

    Example:
        >>> row = pick_random_er_sql()  # doctest: +SKIP
        >>> sorted(row)  # doctest: +SKIP
        ['category', 'emotion', 'expectation', 'id', 'reality', 'theme']
        >>> pick_random_er_sql()  # doctest: +SKIP
        Traceback (most recent call last):
        RuntimeError: expectation_reality table is empty. Import your ER rows first.
    """
    r = db.fetch_one(f"""
        SELECT id, category, theme, expectation, reality, emotion
        FROM {ER_TABLE}
        ORDER BY RANDOM()
        LIMIT 1
    """)
    if not r:
        raise RuntimeError(f"{ER_TABLE} table is empty. Import your ER rows first.")
    return r

# =========================
# Draft creation
# =========================

def build_combo_text(C: Dict[str, Any], er: Dict[str, Any], expectation_final: str) -> str:
    """
    Build the readable summary stored with a draft.

    Format: ``[context | fields] [ER#id | category | theme] EXPECTATION: ... | REALITY: ...``

    Args:
        C: The context dictionary.
        er: The Expectation/Reality row.
        expectation_final: The expectation text chosen for the draft.

    Returns:
        The combined text.

    Example:
        >>> build_combo_text({"id": "Context00001", "city": "Lagos"},
        ...                  {"id": 7, "category": "work", "theme": "money", "reality": "it broke"}, "EXP")
        '[Context00001 | city=Lagos] [ER#7 | work | money] EXPECTATION: EXP | REALITY: it broke'
        >>> build_combo_text({"id": "Context00002"},
        ...                  {"id": 7, "category": "work", "theme": "money", "reality": "it broke"}, "EXP")
        '[Context00002 | context=unspecified] [ER#7 | work | money] EXPECTATION: EXP | REALITY: it broke'
    """
    ctx_bits = [f"{k}={v}" for k, v in C.items() if k != "id"]
    ctx_summary = ", ".join(ctx_bits) if ctx_bits else "context=unspecified"
    return (
        f"[{C.get('id')} | {ctx_summary}] "
        f"[ER#{er.get('id')} | {er.get('category')} | {er.get('theme')}] "
        f"EXPECTATION: {expectation_final} | REALITY: {er.get('reality')}"
    )

def tags_from(C: Dict[str, Any], er: Dict[str, Any], expectation_final: str) -> Dict[str, Any]:
    """
    Build the tag dictionary for a draft.

    Context fields become tags. The ER category, theme and emotion are added, along
    with the polarity of the expectation and of the reality. The result is passed
    through :func:`normalize_tags`.

    Args:
        C: The context dictionary.
        er: The Expectation/Reality row.
        expectation_final: The expectation text.

    Returns:
        A dictionary of ``str -> list of str``.

    Example:
        >>> tags = tags_from({"id": "Context00001", "city": "Lagos"},
        ...                  {"category": "work", "theme": "money", "emotion": "stress", "reality": "it broke"},
        ...                  "everything will be easy")
        >>> sorted(tags)
        ['city', 'er_category', 'er_emotion', 'er_theme', 'expectation_polarity', 'reality_polarity']
        >>> tags["reality_polarity"]
        ['negative']
    """
    tags: Dict[str, Any] = {}
    for k, v in C.items():
        if k != "id":
            tags.setdefault(k, []).append(v)

    tags.setdefault("er_category", []).append(er.get("category", "unknown"))
    tags.setdefault("er_theme", []).append(er.get("theme", "unknown"))
    tags.setdefault("er_emotion", []).append(er.get("emotion", "unknown"))

    # polarity tags (HARD RULE: must be opposite, non-neutral)
    tags.setdefault("expectation_polarity", []).append(polarity(expectation_final))
    tags.setdefault("reality_polarity", []).append(polarity(er.get("reality", "")))

    return normalize_tags(tags)

def meme_score(C: Dict[str, Any], expectation_final: str, reality_text: str, er: Dict[str, Any]) -> float:
    """
    Score a draft for ranking, starting from 1.0.

    Multipliers:
        - x1.10 for evening or night contexts
        - x1.10 when the expectation is 20 to 85 characters long
        - x0.90 when it is longer than 140 characters
        - x1.05 for emotions such as frustration, stress, irony, panic, or chaos

    Args:
        C: The context dictionary.
        expectation_final: The expectation text.
        reality_text: The reality text. Not used in the score yet.
        er: The Expectation/Reality row, used for the emotion.

    Returns:
        The score, rounded to two decimals.

    Example:
        >>> meme_score({"time_of_the_day": "night"}, "x" * 30, "", {"emotion": "stress"})
        1.27
        >>> meme_score({}, "short", "", {})
        1.0
    """
    base = 1.0

    if C.get("time_of_the_day") in ("evening", "night", "late_night"):
        base *= 1.10

    L = len((expectation_final or "").strip())
    if 20 <= L <= 85:
        base *= 1.10
    elif L > 140:
        base *= 0.90

    emo = (er.get("emotion") or "").lower()
    if any(x in emo for x in ["frustr", "stress", "irony", "panic", "chaos"]):
        base *= 1.05

    return round(base, 2)

def make_draft_id(context_id: str, er_id: int, combo_text: str) -> str:
    """
    Make a stable ID for a draft from its context, ER row, and combo text.

    The same inputs always give the same ID, so repeated drafts are skipped.

    Args:
        context_id: The context ID, for example ``Context00001``.
        er_id: The ER row's ID.
        combo_text: The combined summary text.

    Returns:
        A 40-character SHA-1 hex string.

    Example:
        >>> len(make_draft_id("Context00001", 7, "text"))
        40
        >>> make_draft_id("Context00001", 7, "text") == make_draft_id("Context00001", 7, "text")
        True
    """
    raw = f"{context_id}||{er_id}||{combo_text}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def save_meme_text_to_file(draft_id: str, expectation_text: str) -> None:
    """
    Save the expectation text to ``MEME_TEXT_DIR`` as ``<draft_id>.txt``.

    The text is stripped and saved with a trailing newline.

    Args:
        draft_id: The draft's ID, used as the file name.
        expectation_text: The text to save.

    Example:
        >>> save_meme_text_to_file("abc123", "everything will be easy")  # doctest: +SKIP
        >>> open(os.path.join(MEME_TEXT_DIR, "abc123.txt")).read()  # doctest: +SKIP
        'everything will be easy'
    """

    path = os.path.join(MEME_TEXT_DIR, f"{draft_id}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write((expectation_text or "").strip() + "\n")

def create_draft(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create one draft: a context, an ER row, and an opposite expectation.

    HARD RULE: Expectation must always be opposite to Reality. The ER row is
    re-picked (up to ``MAX_ER_PICK_TRIES`` times) until the expectation and the
    reality have opposite, non-neutral polarities. The expectation text is saved
    to a file as a side effect.

    Args:
        manifest: The contexts manifest.

    Returns:
        The draft dictionary, ready for :func:`insert_draft`.

    Raises:
        RuntimeError: If no opposite pair is found within ``MAX_ER_PICK_TRIES``.

    Example:
        >>> draft = create_draft(load_manifest())  # doctest: +SKIP
        >>> sorted(draft)[:3]  # doctest: +SKIP
        ['combo_text', 'context_id', 'created_at']
        >>> insert_draft(create_draft(load_manifest()))  # doctest: +SKIP
        True
    """
    C = get_random_context(manifest)

    last_er = None
    for _ in range(MAX_ER_PICK_TRIES):
        er = pick_random_er_sql()

        # ✅ CHANGE (minimal): use mode-switch generator

        expectation_final = generate_expectation(C, er)

        if opposite_ok(expectation_final, er.get("reality", "")):
            combo = build_combo_text(C, er, expectation_final)
            tags = tags_from(C, er, expectation_final)
            draft = {
                "draft_id": make_draft_id(C["id"], er["id"], combo),
                "context_id": C["id"],
                "er_id": er["id"],
                "schema_key": schema_key_from_context(C),
                "expectation_text": expectation_final,
                "reality_text": er["reality"],
                "combo_text": combo,
                "tags_json": json.dumps(tags, ensure_ascii=False),
                "score": meme_score(C, expectation_final, er["reality"], er),
                "created_at": int(time.time())
            }
            save_meme_text_to_file(draft["draft_id"], draft["expectation_text"])
            return draft
        last_er = er

    raise RuntimeError(
        f"Could not find an opposite Expectation/Reality pair after {MAX_ER_PICK_TRIES} tries. "
        f"Last ER tried id={last_er.get('id') if last_er else 'unknown'} "
        f"(polarity exp={polarity(last_er.get('expectation','') if last_er else '')}, "
        f"real={polarity(last_er.get('reality','') if last_er else '')}). "
        f"Consider strengthening POSITIVE_HINTS/NEGATIVE_HINTS or adding explicit polarity tags in ER rows."
    )

def insert_draft(d: Dict[str, Any]) -> bool:
    """
    Insert a draft into the ``drafts`` table.

    Args:
        d: The draft dictionary from :func:`create_draft`.

    Returns:
        ``True`` if the row was inserted, or ``False`` if a draft with the same
        ``draft_id`` already exists.

    Example:
        >>> insert_draft(create_draft(load_manifest()))  # doctest: +SKIP
        True
        >>> insert_draft(create_draft(load_manifest()))  # same draft again  # doctest: +SKIP
        False
    """
    inserted = db.execute_rowcount("""
        INSERT INTO drafts (draft_id, context_id, er_id, schema_key,
                            expectation_text, reality_text, combo_text,
                            tags_json, score, created_at)
        VALUES (:draft_id, :context_id, :er_id, :schema_key,
                :expectation_text, :reality_text, :combo_text,
                :tags_json, :score, :created_at)
        ON CONFLICT (draft_id) DO NOTHING
    """, d)
    return inserted == 1

# =========================
# Media selection (Reality asset suggestion) + HARD "opposite"
# =========================

def load_media_catalog() -> Dict[str, Any]:
    """
    Load the media catalog from ``MEDIA_CATALOG_PATH``.

    Returns:
        The catalog dictionary. If the file does not exist, an empty catalog with
        ``version`` and an empty ``assets`` list is returned.

    Example:
        >>> catalog = load_media_catalog()  # doctest: +SKIP
        >>> len(catalog["assets"])  # doctest: +SKIP
        42
        >>> load_media_catalog()["version"]  # doctest: +SKIP
        '1.0'
    """
    if not os.path.exists(MEDIA_CATALOG_PATH):
        return {"version": "1.0", "assets": []}
    return load_json(MEDIA_CATALOG_PATH)

def suggest_asset_for_draft(
    draft_tags: Dict[str, List[str]],
    expectation_text: str,
    reality_text: str,
    er_emotion: str,
    catalog: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """
    Suggest a media asset for a draft, if the expectation and reality can be opposed.

    Returns ``None`` when either text is neutral, or when both have the same
    polarity. The function ends after those checks in this version, so it returns
    ``None`` in every other case as well. Asset matching is not implemented yet.

    Args:
        draft_tags: The draft's tags.
        expectation_text: The expectation text.
        reality_text: The reality text.
        er_emotion: The ER row's emotion. Not used yet.
        catalog: The media catalog dictionary.

    Returns:
        An asset dictionary, or ``None``.

    Example:
        >>> suggest_asset_for_draft({}, "it will be easy", "a clean win", "", {"assets": []}) is None
        True
        >>> suggest_asset_for_draft({"city": ["Lagos"]}, "everything will be easy",
        ...                         "the bills came late", "", {"assets": []}) is None
        True
    """
    keys = coverage_keys_profile_1(draft_tags)

    exp_pol = polarity(expectation_text)
    real_pol = polarity(reality_text)

    if exp_pol == "neutral" or real_pol == "neutral":
        return None

    if exp_pol == real_pol:
        return None