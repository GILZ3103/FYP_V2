"""Evidence registry: stores sources, exact quotes, checklists and reviews, and calculates every status.

Usage: python .claude/skills/evidence-registry/scripts/evidence.py <command> [words]
Commands that store something read one JSON object from standard input (see SKILL.md).
Agents may use: add-source, add-evidence, critique, check, find, render.
Only the main session, after the Sponsor's answer: freeze-checklist, sponsor-decide, mark-key.
"""

import datetime
import difflib
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REFERENCES_FOLDER = Path(__file__).resolve().parents[4] / "Documentation" / "References"
TIMEOUT_S = 12
MAX_PARALLEL_REQUESTS = 2          # Crossref answers "too many requests" above this
SMALL_STUDY_PARTICIPANTS = 10      # Sponsor, 2026-12-25: count, but flag under 10
MIN_QUOTE_CHARACTERS = 25          # after normalising; shorter quotes match by accident
MIN_FULL_TEXT_CHARACTERS = 8000

SOURCE_TYPES = ("peer-reviewed", "review", "thesis", "dataset", "preprint", "manual", "website")
TYPES_NOT_COUNTED = ("preprint", "website")
TYPES_PEER_REVIEWED = ("peer-reviewed", "review")
CLAIM_TYPES = ("METHOD", "ACCURACY")
VERDICTS = ("SUPPORTS", "PARTLY SUPPORTS", "DOES NOT SUPPORT", "CONTRADICTS")
TASKS = ("real-one-arm", "imagined", "left-right-hand", "robot-moved", "other", "none")
OBJECTIONS = ("BLOCKING", "CAUTION", "NO OBJECTION")
ANSWERS = ("PASS", "FAIL", "CANNOT TELL")


class RegistryError(Exception):
    """The input breaks a rule of the registry; nothing was stored."""


# ── Storage ──────────────────────────────────────────────────────────────────

def read_records(file_name):
    """Return all records of a .jsonl file as a dict: ID → record."""
    file_path = REFERENCES_FOLDER / file_name
    if not file_path.exists():
        return {}
    lines = file_path.read_text(encoding="utf-8").splitlines()
    return {record["id"]: record for record in map(json.loads, filter(str.strip, lines))}


def write_text(file_path, text):
    """Write through a temporary file, so an interrupted run never leaves half a registry."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(dir=file_path.parent, suffix=".tmp")
    with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as temporary_file:
        temporary_file.write(text)
    os.replace(temporary_name, file_path)


def write_records(file_name, records):
    # ponytail: whole-file rewrite without a lock; run one writing agent at a time (the research skill does)
    write_text(REFERENCES_FOLDER / file_name,
               "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records.values()))


def today():
    return datetime.date.today().isoformat()


def next_id(records, prefix):
    numbers = [int(record_id[len(prefix):]) for record_id in records if record_id.startswith(prefix)]
    return f"{prefix}{max(numbers, default=0) + 1:03d}"


def require(record, field, allowed=None):
    """Return record[field]; raise RegistryError if it is empty or not one of the allowed values."""
    value = record.get(field)
    if value in (None, "", []):
        raise RegistryError(f"missing field: {field}")
    if allowed and value not in allowed:
        raise RegistryError(f"{field} must be one of {', '.join(allowed)}; got {value!r}")
    return value


# ── Text comparison ──────────────────────────────────────────────────────────

def normalise(text):
    """Keep letters, digits and the signs that carry a value, so line breaks and hyphenation do not matter."""
    text = unicodedata.normalize("NFKC", text).lower().replace("−", "-")
    text = re.sub(r"\[\d[\d,\s–-]*\]", "", text)                 # numbered citations such as [29] or [3, 4]
    text = re.sub(r"(?<=[\s(=])-(?=\d)", "minus", text)         # a minus sign is a value, a hyphen is not
    return "".join(character for character in text if character.isalnum() or character in ".%<>=±≥≤×+/")


def quote_in_text(quote, full_text):
    """True if the quote stands in the text word for word. ⟦…⟧ marks citations, which a quote may leave out."""
    if len(normalise(quote)) < MIN_QUOTE_CHARACTERS:
        raise RegistryError(f"quote too short: at least {MIN_QUOTE_CHARACTERS} letters and digits are needed")
    with_citations = re.sub(r"[⟦⟧]", "", full_text)
    without_citations = re.sub(r"⟦.*?⟧", "", full_text)
    return any(normalise(quote) in normalise(variant) for variant in (with_citations, without_citations))


def plain_name(name):
    return "".join(character for character in unicodedata.normalize("NFKD", name).lower() if character.isalpha())


def author_key(family, given):
    """Family name plus first initial. Some records hold the whole name in one field ("Kai Keng Ang")."""
    if not given and len(family.split()) > 1:
        given, family = family.split()[0], family.split()[-1]
    return plain_name(family) + plain_name(given)[:1]


# ── Official records and full texts ──────────────────────────────────────────

def http_get(url):
    """Return the bytes at an http(s) address; None if it does not exist (404)."""
    if not url.lower().startswith(("https://", "http://")):
        raise RegistryError(f"only web addresses are allowed: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (evidence-registry)"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if error.code != 429 or attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))


def official_record(doi):
    """Return title, authors, years, venue, type and retraction state from Crossref, else DataCite."""
    quoted_doi = urllib.parse.quote(doi)
    answer = http_get(f"https://api.crossref.org/works/{quoted_doi}")
    if answer:
        work = json.loads(answer)["message"]
        years = {work[field]["date-parts"][0][0] for field in ("issued", "published-print", "published-online")
                 if work.get(field, {}).get("date-parts", [[None]])[0][0]}
        title = html.unescape((work.get("title") or [""])[0])
        updates = " ".join(update.get("type", "") for update in work.get("updated-by", [])).lower()
        return {"title": title, "years": sorted(years), "is_preprint": work.get("type") == "posted-content",
                "authors": [[author.get("family") or author.get("name", ""), author.get("given", "")]
                            for author in work.get("author", [])],
                "venue": html.unescape((work.get("container-title") or [work.get("publisher", "")])[0]),
                "volume": work.get("volume", ""), "pages": re.sub(r"\?+", "-", work.get("page") or work.get("article-number", "")),   # Crossref holds "377???381"
                "retracted": "retract" in updates or "withdraw" in updates or title.lower().startswith("retracted")}
    answer = http_get(f"https://api.datacite.org/dois/{quoted_doi}")
    if answer:
        work = json.loads(answer)["data"]["attributes"]
        return {"title": work["titles"][0]["title"], "years": [int(work["publicationYear"])], "is_preprint": False,
                "authors": [[creator.get("familyName") or creator["name"], creator.get("givenName") or ""]
                            for creator in work["creators"]],
                "venue": work.get("publisher") if isinstance(work.get("publisher"), str) else "",
                "volume": "", "pages": "", "retracted": False}
    raise RegistryError(f"DOI not found in Crossref or DataCite: {doi}")


def strip_markup(markup):
    """Turn article XML or HTML into plain text; literature citations are kept between ⟦ and ⟧."""
    markup = re.sub(r"(?is)<(script|style|ref-list)\b.*?</\1>", " ", markup)
    markup = re.sub(r'(?is)<xref[^>]*ref-type="bibr"[^>]*>(.*?)</xref>', r"⟦\1⟧", markup)
    markup = re.sub(r"(?s)\\documentclass.*?\\begin\{document\}|\\end\{document\}", " ", markup)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", markup))).strip()


def pdf_to_text(pdf_path):
    return subprocess.run(["pdftotext", "-enc", "UTF-8", str(pdf_path), "-"], capture_output=True, check=True,
                          timeout=60).stdout.decode("utf-8", "replace")


def carries_title(source, text):
    """True if the text shows the source's own title. PubMed also returns papers that only mention the DOI."""
    return normalise(source["title"])[:40] in normalise(text[:6000])


def fetch_text(source):
    """Return (access, text): 'full text', 'abstract only' or 'not opened'.

    Order: the Sponsor's PDF, PubMed Central, text_url. A text without the source's own title is never used.
    """
    # Step 1: a PDF the Sponsor put into Documentation/References/
    if source.get("pdf_file"):
        pdf_path = (REFERENCES_FOLDER / source["pdf_file"]).resolve()
        if not pdf_path.is_relative_to(REFERENCES_FOLDER.resolve()):
            raise RegistryError("pdf_file must be inside Documentation/References/")
        text = pdf_to_text(pdf_path)
        if not carries_title(source, text):
            raise RegistryError("the PDF does not show the title on its first pages: wrong file, or a scan without text")
        return "full text", text
    # Step 2: PubMed Central
    abstract = ""
    if source.get("doi"):
        eutils = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
        term = urllib.parse.quote(f'"{source["doi"]}"[doi]')
        for database in ("pmc", "pubmed"):
            found = http_get(f"{eutils}/esearch.fcgi?db={database}&retmode=json&term={term}")
            record_ids = json.loads(found)["esearchresult"].get("idlist", []) if found else []
            if len(record_ids) != 1:
                continue
            markup = http_get(f"{eutils}/efetch.fcgi?db={database}&retmode=xml&id={record_ids[0]}")
            markup = markup.decode("utf-8", "replace") if markup else ""
            text = strip_markup(markup)
            if not carries_title(source, text):
                continue
            if database == "pmc" and "<body" in markup:
                return "full text", text
            if "<abstract" in markup.lower():
                abstract = text
    # Step 3: an open web page or PDF named by the validator
    if source.get("text_url"):
        content = http_get(source["text_url"]) or b""
        if content.startswith(b"%PDF"):
            with tempfile.TemporaryDirectory() as folder:
                pdf_path = Path(folder) / "source.pdf"
                pdf_path.write_bytes(content)
                text = pdf_to_text(pdf_path)
        else:
            text = strip_markup(content.decode("utf-8", "replace"))
        if not carries_title(source, text):
            raise RegistryError("the page at text_url does not contain the title: wrong page, login page or blocked")
        if len(text) >= MIN_FULL_TEXT_CHARACTERS or source["type"] in ("manual", "website"):
            return "full text", text
        abstract = abstract or text
    return ("abstract only", abstract) if abstract else ("not opened", "")


# ── Commands: sources ────────────────────────────────────────────────────────

def prepare_source(entry):
    """Check one source against its official record and fetch its text. Stores nothing."""
    source = {"title": require(entry, "title"), "type": require(entry, "type", SOURCE_TYPES),
              "year": int(require(entry, "year")), "doi": entry.get("doi", "").lower().split("doi.org/")[-1],
              "participants": entry.get("participants"), "text_url": entry.get("text_url", ""),
              "pdf_file": entry.get("pdf_file", "")}
    # Step 1: compare with the official record
    if source["doi"]:
        record = official_record(source["doi"])
        summary = f"{record['authors'][0][0] if record['authors'] else '?'} {record['years']}, {record['title']}"
        similarity = difflib.SequenceMatcher(None, normalise(source["title"]), normalise(record["title"])).ratio()
        if similarity < 0.85 and not normalise(record["title"]).startswith(normalise(source["title"])):
            raise RegistryError(f"title does not match the DOI. Official record: {summary}")
        if source["year"] not in record["years"]:
            raise RegistryError(f"year {source['year']} does not match the DOI. Official record: {summary}")
        first_author = plain_name(require(entry, "authors")[0])
        official_author = plain_name(record["authors"][0][0]) if record["authors"] else first_author
        if official_author not in first_author and first_author not in official_author:
            raise RegistryError(f"first author does not match the DOI. Official record: {summary}")
        source.update({field: record[field] for field in ("title", "authors", "venue", "volume", "pages", "retracted")})
        source["type"] = "preprint" if record["is_preprint"] else source["type"]
        source["url"] = f"https://doi.org/{source['doi']}"
    else:
        # A source without a DOI is only accepted for these types, and its page must show the title.
        if source["type"] not in ("thesis", "manual", "website", "dataset"):
            raise RegistryError(f"a {source['type']} source needs a DOI")
        source["url"] = source["text_url"] or require(entry, "url")
        source.update(authors=[[name, ""] for name in require(entry, "authors")], venue=entry.get("venue", ""),
                      volume="", pages="", retracted=False)
    # Step 2: fetch the text; a failed download is not a reason to lose a checked citation
    try:
        source["access"], source["text"] = fetch_text(source)
    except (OSError, subprocess.SubprocessError, RegistryError) as error:
        source["access"], source["text"], source["access_note"] = "not opened", "", str(error)
    return source


def add_source(payload):
    """Store one source, or a list of them. A source already known (same DOI or link) keeps its ID."""
    entries = payload if isinstance(payload, list) else [payload]

    def prepare_or_explain(entry):
        try:
            return prepare_source(entry)
        except (RegistryError, OSError, ValueError, KeyError) as error:
            return f"REFUSED: {entry.get('title', '?')[:70]}: {error}"

    with ThreadPoolExecutor(MAX_PARALLEL_REQUESTS) as executor:
        prepared_sources = list(executor.map(prepare_or_explain, entries))
    sources, messages = read_records("sources.jsonl"), []
    for source in prepared_sources:
        if isinstance(source, str):
            messages.append(source)
            continue
        # LF only: the text is read back with LF, and check() compares its hash
        text = source.pop("text").replace("\r\n", "\n").replace("\r", "\n")
        known = next((record for record in sources.values() if record["url"] == source["url"]), None)
        source_id = known["id"] if known else next_id(sources, "S")
        if known and known["access"] == "full text" and source["access"] != "full text":
            messages.append(f"{source_id} already stored with full text")
            continue
        source = {"id": source_id, **(known or {"key_source": None, "added": today()}), **source}
        source["text_sha256"] = hashlib.sha256(text.encode()).hexdigest() if text else ""
        if text:
            write_text(REFERENCES_FOLDER / "full_text" / f"{source_id}.txt", text)
        sources[source_id] = source
        state = "RETRACTED" if source["retracted"] else source["access"]
        messages.append(f"{source_id} | {state} | {cite(source)}")
    write_records("sources.jsonl", sources)
    refused = any(message.startswith("REFUSED") for message in messages)
    return "\n".join(messages), refused


def cite(source):
    authors = source["authors"]
    names = authors[0][0] + (" et al." if len(authors) > 2 else f" & {authors[1][0]}" if len(authors) == 2 else "")
    place = " ".join(part for part in (source["venue"], source["volume"], source["pages"]) if part)
    return f"{names} ({source['year']}). {source['title']}. {place}. {source['url']}"


def mark_key(payload):
    """Name a source as the Sponsor's key source."""
    sources = read_records("sources.jsonl")
    source = sources.get(require(payload, "source_id")) or fail(f"unknown source {payload['source_id']}")
    source["key_source"] = {"date": today(), "sponsor_words": require(payload, "sponsor_words")}
    write_records("sources.jsonl", sources)
    return f"{source['id']} is now a KEY SOURCE", False


def fail(message):
    raise RegistryError(message)


# ── Commands: claims ─────────────────────────────────────────────────────────

def stored_text(source_id):
    text_path = REFERENCES_FOLDER / "full_text" / f"{source_id}.txt"
    return text_path.read_text(encoding="utf-8") if text_path.exists() else None


def add_evidence(payload):
    """Add one source's quote to a claim. Without claim_id a new claim is created."""
    claims, sources = read_records("evidence.jsonl"), read_records("sources.jsonl")
    source = sources.get(require(payload, "source_id")) or fail(f"unknown source {payload['source_id']}")
    # Step 1: the claim
    if payload.get("claim_id"):
        claim = claims.get(payload["claim_id"]) or fail(f"unknown claim {payload['claim_id']}")
    else:
        area = require(payload, "question").split("-")[0]
        claim = {"id": next_id(claims, f"{area}-E"), "question": payload["question"],
                 "claim": require(payload, "claim"), "claim_type": require(payload, "claim_type", CLAIM_TYPES),
                 "entries": [], "critic": None, "sponsor": None, "added": today()}
    # Step 2: the quote, checked against the stored text
    entry = {"source": source["id"], "quote": require(payload, "quote"), "section": require(payload, "section"),
             "verdict": require(payload, "verdict", VERDICTS), "task": require(payload, "task", TASKS),
             "data_name": require(payload, "data_name"), "reason": require(payload, "reason"),
             "difference_from_our_setup": require(payload, "difference_from_our_setup")}
    text = stored_text(source["id"])
    if text is None:
        raise RegistryError(f"{source['id']} has no stored text ({source['access']}): ask the Sponsor for the PDF")
    entry["quote_found"] = quote_in_text(entry["quote"], text)
    # Step 3: store; new evidence makes an earlier review of this claim out of date
    claim["entries"] = [old for old in claim["entries"]
                        if (old["source"], old["quote"]) != (entry["source"], entry["quote"])] + [entry]
    claim["critic"] = None
    claims[claim["id"]] = claim
    write_records("evidence.jsonl", claims)
    result = "quote found word for word" if entry["quote_found"] else "QUOTE NOT FOUND in the stored text"
    return f"{claim['id']} | {result} | {describe_status(claim, sources)}", not entry["quote_found"]


def are_independent(first, second, sources):
    """Different data and no shared author (family name plus first initial)."""
    author_sets = [{author_key(family, given) for family, given in sources[entry["source"]]["authors"]}
                   for entry in (first, second)]
    different_data = plain_name(first["data_name"]) != plain_name(second["data_name"]) or \
        first["data_name"].lower() == second["data_name"].lower() == "none"
    return not author_sets[0] & author_sets[1] and different_data


def claim_status(claim, sources):
    """Return (status, reasons). This is the only place where a status is decided."""
    # Step 1: false quotes and retracted papers never count
    usable = [entry for entry in claim["entries"]
              if entry["quote_found"] and not sources[entry["source"]]["retracted"]]
    decision = claim["sponsor"] or {}
    if not usable:
        return "REJECTED", ["no source left: quote not found, or paper retracted"]
    if decision.get("decision") == "drop":
        return "REJECTED", [f"dropped by the Sponsor: {decision['reason']}"]
    if decision.get("decision") == "keep":
        return "KEPT BY SPONSOR", [f"Sponsor: {decision['reason']} ({decision['date']})"]
    supporting = [entry for entry in usable if entry["verdict"] == "SUPPORTS"]
    if any(sources[entry["source"]]["key_source"] for entry in supporting):
        return "KEY SOURCE", ["named by the Sponsor; not cross-checked by this label"]
    # Step 2: which supporting sources count for this type of claim
    reasons = []
    counted = [entry for entry in supporting
               if sources[entry["source"]]["type"] not in TYPES_NOT_COUNTED
               and sources[entry["source"]]["access"] == "full text"]
    if len(counted) < len(supporting):
        reasons.append("preprint, website or abstract-only source not counted")
    if claim["claim_type"] == "ACCURACY":
        counted = [entry for entry in counted if entry["task"] in ("real-one-arm", "imagined")]
        if not any(entry["task"] == "real-one-arm" for entry in counted):
            reasons.append("no study with real one-arm movement")

    def is_small(entry):
        participants = sources[entry["source"]]["participants"]
        return participants < SMALL_STUDY_PARTICIPANTS if participants is not None \
            else claim["claim_type"] == "ACCURACY"

    pairs = [(first, second) for index, first in enumerate(counted) for second in counted[index + 1:]
             if are_independent(first, second, sources)]
    reviewed_pairs = [pair for pair in pairs
                      if any(sources[entry["source"]]["type"] in TYPES_PEER_REVIEWED for entry in pair)]
    if not pairs:
        reasons.append("fewer than 2 independent sources")
    elif not reviewed_pairs:
        reasons.append("no peer-reviewed source")
    elif all(is_small(first) and is_small(second) for first, second in reviewed_pairs):
        reasons.append(f"only studies with fewer than {SMALL_STUDY_PARTICIPANTS} or unknown participants")
    if any(entry["verdict"] == "CONTRADICTS" for entry in usable):
        reasons.append("sources disagree")
    # Step 3: the critic and the frozen checklist
    reasons += review_gaps(claim)
    return ("TO REVIEW", reasons) if reasons else ("VERIFIED", [])


def review_gaps(claim):
    """Return what the critic's second pass still leaves open for this claim."""
    if not claim["critic"]:
        return ["not yet reviewed by the critic"]
    gaps = ["blocking objection by the critic"] if claim["critic"]["objection"] == "BLOCKING" else []
    try:
        checklist = read_checklist(claim["question"])
    except RegistryError as error:
        return gaps + [str(error)]
    review = read_records("reviews.jsonl").get(claim["question"], {"answers": {}})
    answers = {**review["answers"], **claim["critic"]["answers"]}
    for item in checklist["items"]:
        if item["sponsor"] == "remove" or item["applies_to"] == "design":
            continue
        result = answers.get(item["id"], {}).get("result", "no answer")
        if result == "no answer" or (result != "PASS" and item["severity"] == "BLOCKING" and item["sponsor"] == "keep"):
            gaps.append(f"checklist {item['id']}: {result}")
    return gaps


def describe_status(claim, sources):
    status, reasons = claim_status(claim, sources)
    return status + (f" ({'; '.join(reasons)})" if reasons else "")


# ── Commands: checklist, critic, Sponsor ─────────────────────────────────────

def checklist_hash(checklist):
    content = {key: value for key, value in checklist.items() if key != "sha256"}
    return hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_checklist(question):
    checklist_path = REFERENCES_FOLDER / "checklists" / f"{question}.json"
    if not checklist_path.exists():
        raise RegistryError(f"no frozen checklist for {question}")
    checklist = json.loads(checklist_path.read_text(encoding="utf-8"))
    if checklist["sha256"] != checklist_hash(checklist):
        raise RegistryError(f"checklist {question} was changed after freezing")
    return checklist


def freeze_checklist(payload):
    """Freeze the critic's checklist after the Sponsor decided on every item that rules something out."""
    question = require(payload, "question")
    if not re.fullmatch(r"[A-Z]+-Q\d+", question):
        raise RegistryError("question must look like EEG-Q01")
    items = require(payload, "items")
    for item in items:
        for field in ("id", "failure", "check", "pass", "fail", "would_rule_out"):
            require(item, field)
        require(item, "severity", ("BLOCKING", "CAUTION"))
        item.setdefault("applies_to", "both")
        require(item, "applies_to", ("claim", "design", "both"))
        if item["would_rule_out"].strip().lower() == "nothing":
            item.setdefault("sponsor", "keep")
        elif item.get("sponsor") not in ("keep", "caution", "remove"):
            raise RegistryError(f"{item['id']} would rule out '{item['would_rule_out']}': the Sponsor must decide "
                                "keep, caution or remove")
    if len({item["id"] for item in items}) != len(items):
        raise RegistryError("two checklist items share an ID")
    checklist = {"question": question, "text": require(payload, "text"), "items": items, "date": today(),
                 "sponsor_words": require(payload, "sponsor_words"), "version": 1}
    checklist_path = REFERENCES_FOLDER / "checklists" / f"{question}.json"
    if checklist_path.exists():                                   # reopened by the Sponsor: keep the old version
        old_text = checklist_path.read_text(encoding="utf-8")
        checklist["version"] = json.loads(old_text)["version"] + 1
        write_text(checklist_path.with_name(f"{question}.v{checklist['version'] - 1}.json"), old_text)
    checklist["sha256"] = checklist_hash(checklist)
    write_text(checklist_path, json.dumps(checklist, ensure_ascii=False, indent=1))
    return f"checklist {question} version {checklist['version']} frozen with {len(items)} items", False


def critique(payload):
    """Record the critic's second pass: for one claim (claim_id), or for the whole question and its design."""
    answers = payload.get("answers", {})
    for item_id, answer in answers.items():
        require(answer, "result", ANSWERS)
        require(answer, "evidence")
    if payload.get("claim_id"):
        claims = read_records("evidence.jsonl")
        claim = claims.get(payload["claim_id"]) or fail(f"unknown claim {payload['claim_id']}")
        known_items, reviewed_question = read_checklist(claim["question"])["items"], None
        claim["critic"] = {"objection": require(payload, "objection", OBJECTIONS), "answers": answers,
                           "reason": require(payload, "reason"), "date": today(),
                           "opposing_search": require(payload, "opposing_search"),
                           "would_settle": payload.get("would_settle", ""), "goes_back_to": payload.get("goes_back_to", ""),
                           "loss_if_dropped": require(payload, "loss_if_dropped")
                           if payload["objection"] == "BLOCKING" else ""}
    else:
        reviewed_question = require(payload, "question")
        known_items = read_checklist(reviewed_question)["items"]
    unknown_items = set(answers) - {item["id"] for item in known_items}
    if unknown_items:
        raise RegistryError(f"not on the frozen checklist: {', '.join(sorted(unknown_items))}")
    if reviewed_question is None:
        write_records("evidence.jsonl", claims)
        return f"{claim['id']} | {describe_status(claim, read_records('sources.jsonl'))}", False
    for step in payload.get("design_steps", []):
        require(step, "step")
        require(step, "objection", OBJECTIONS)
        require(step, "reason")
    reviews = read_records("reviews.jsonl")
    reviews[reviewed_question] = {"id": reviewed_question, "date": today(), "answers": answers,
                                  "design_steps": payload.get("design_steps", []),
                                  "new_failures": payload.get("new_failures", [])}
    write_records("reviews.jsonl", reviews)
    missing = [item["id"] for item in known_items if item["sponsor"] != "remove" and item["id"] not in answers]
    return f"{reviewed_question} review stored. Items without a general answer: {', '.join(missing) or 'none'}", False


def sponsor_decide(payload):
    """Record the Sponsor's decision on a claim the critic objected to."""
    claims = read_records("evidence.jsonl")
    claim = claims.get(require(payload, "claim_id")) or fail(f"unknown claim {payload['claim_id']}")
    claim["sponsor"] = {"decision": require(payload, "decision", ("keep", "drop", "test")), "date": today(),
                        "reason": require(payload, "reason"), "sponsor_words": require(payload, "sponsor_words")}
    write_records("evidence.jsonl", claims)
    return f"{claim['id']} | {describe_status(claim, read_records('sources.jsonl'))}", False


# ── Commands: find, check, render ────────────────────────────────────────────

def claim_card(claim, sources):
    lines = [f"{claim['id']} | {describe_status(claim, sources)}", f"  Claim: {claim['claim']}"]
    for entry in claim["entries"]:
        source = sources[entry["source"]]
        participants = source["participants"]
        lines += [f"  [{entry['verdict']}] {cite(source)}",
                  f"    \"{entry['quote']}\" ({entry['section']})" + ("" if entry["quote_found"] else "  << NOT FOUND"),
                  f"    task: {entry['task']}; participants: {participants if participants is not None else 'unknown'}; "
                  f"differs from us: {entry['difference_from_our_setup']}",
                  f"    stored copy: Documentation/References/full_text/{source['id']}.txt"]
    if claim["critic"]:
        lines.append(f"  Critic: {claim['critic']['objection']}: {claim['critic']['reason']}")
    return "\n".join(lines)


def find(words):
    """Search claims, quotes, sources and stored texts, offline. An ID or DOI returns that record."""
    wanted = normalise(words)
    if not wanted:
        raise RegistryError("nothing to search for")
    claims, sources = read_records("evidence.jsonl"), read_records("sources.jsonl")
    word_list = [normalise(word) for word in words.split() if normalise(word)]

    def matches(record):
        haystack = normalise(json.dumps(record, ensure_ascii=False))
        return wanted in haystack or all(word in haystack for word in word_list)

    exact_id = words.strip().upper()
    if exact_id in claims:
        return claim_card(claims[exact_id], sources), False
    found_claims = [claim_card(claim, sources) for claim in claims.values()
                    if matches(claim) or any(entry["source"] == exact_id for entry in claim["entries"])]
    found_sources = [f"{source['id']} | {source['access']} | {cite(source)}" for source in sources.values()
                     if source["id"] == exact_id or (exact_id not in sources and matches(source))]
    passages = []
    if len(wanted) >= 6 and exact_id not in sources:
        pattern = re.compile(r"\W+".join(map(re.escape, words.split())), re.IGNORECASE)
        for source_id in sources:
            hit = pattern.search(stored_text(source_id) or "")
            if hit:
                passages.append(f"{source_id}: … {hit.string[max(0, hit.start() - 120):hit.end() + 160]} …")
    sections = (("CLAIMS", found_claims), ("SOURCES", found_sources), ("IN STORED TEXTS", passages[:8]))
    output = "\n\n".join(f"{name} ({len(found)})\n" + "\n".join(found) for name, found in sections if found)
    return output or f"nothing found for: {words}", not output


def check():
    """Re-check every quote, stored text and frozen checklist."""
    claims, sources = read_records("evidence.jsonl"), read_records("sources.jsonl")
    problems, notes = [], []
    for source in sources.values():
        text = stored_text(source["id"])
        if text is None and source["text_sha256"]:
            notes.append(f"{source['id']}: stored text missing on this computer (not kept in git)")
        elif text is not None and hashlib.sha256(text.encode()).hexdigest() != source["text_sha256"]:
            problems.append(f"{source['id']}: stored text was changed")
    for claim in claims.values():
        for entry in claim["entries"]:
            text = stored_text(entry["source"])
            if text is not None and quote_in_text(entry["quote"], text) != entry["quote_found"]:
                problems.append(f"{claim['id']}: quote from {entry['source']} no longer matches its record")
    for checklist_path in sorted((REFERENCES_FOLDER / "checklists").glob("*-Q*.json")):
        checklist = json.loads(checklist_path.read_text(encoding="utf-8"))
        if checklist["sha256"] != checklist_hash(checklist):
            problems.append(f"{checklist_path.name}: changed after freezing")
    statuses = [claim_status(claim, sources)[0] for claim in claims.values()]
    summary = ", ".join(f"{statuses.count(status)} {status}" for status in sorted(set(statuses))) or "no claims yet"
    lines = [f"{len(sources)} sources, {len(claims)} claims: {summary}"]
    lines += [f"NOTE {note}" for note in notes] + [f"PROBLEM {problem}" for problem in problems]
    return "\n".join(lines + ([] if problems else ["OK"])), bool(problems)


def table_cell(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def claim_table(claims, sources):
    rows = ["| ID | Claim | Status and reason | Exact quote and source | Critic |", "|---|---|---|---|---|"]
    for claim in claims:
        quotes = "<br>".join(
            f"{entry['verdict']}: “{table_cell(entry['quote'])}” ({table_cell(entry['section'])}; {entry['task']}) "
            f"[{entry['source']}]({sources[entry['source']]['url']})" for entry in claim["entries"])
        critic = f"{claim['critic']['objection']}: {claim['critic']['reason']}" if claim["critic"] else "—"
        rows.append(f"| {claim['id']} | {table_cell(claim['claim'])} | {table_cell(describe_status(claim, sources))} "
                    f"| {quotes} | {table_cell(critic)} |")
    return "\n".join(rows)


def render():
    """Rebuild EVIDENCE.md and TO_REVIEW.md from the registry."""
    claims, sources = read_records("evidence.jsonl"), read_records("sources.jsonl")
    groups = {}
    for claim in claims.values():
        groups.setdefault(claim_status(claim, sources)[0], []).append(claim)
    header = "Made by the evidence registry (`render`). Do not edit by hand.\n"
    page = [f"# Evidence\n\n{header}\nClaims waiting for you: [TO_REVIEW.md](TO_REVIEW.md)."]
    for status in ("KEY SOURCE", "VERIFIED", "KEPT BY SPONSOR"):
        page.append(f"## {status}\n\n" + (claim_table(groups[status], sources) if status in groups else "None yet."))
    used = {entry["source"] for claim in claims.values() for entry in claim["entries"]}
    rows = ["| ID | Source | Type | People | Text | Used |", "|---|---|---|---|---|---|"]
    for source in sources.values():
        marks = " **KEY**" * bool(source["key_source"]) + " **RETRACTED**" * source["retracted"]
        participants = source["participants"]
        rows.append(f"| {source['id']}{marks} | {table_cell(cite(source))} | {source['type']} | "
                    f"{participants if participants is not None else '?'} | {source['access']} | "
                    f"{'yes' if source['id'] in used else 'citation checked only'} |")
    page.append("## All sources\n\n" + "\n".join(rows))
    write_text(REFERENCES_FOLDER / "EVIDENCE.md", "\n\n".join(page) + "\n")

    review = [f"# To review\n\n{header}\nNothing on this page is a source of truth yet. "
              "Checked claims: [EVIDENCE.md](EVIDENCE.md)."]
    for status, title in (("TO REVIEW", "Claims that need you or more evidence"), ("REJECTED", "Rejected claims")):
        review.append(f"## {title}\n\n" + (claim_table(groups[status], sources) if status in groups else "None."))
    unread = [f"- {source['id']}: {cite(source)}" for source in sources.values() if source["access"] != "full text"]
    review.append("## Papers the agents could not read in full\n\nDownload the PDF into "
                  "`Documentation/References/full_text/` (not kept in git) and tell the Product Manager the ID.\n\n"
                  + ("\n".join(unread) or "None."))
    write_text(REFERENCES_FOLDER / "TO_REVIEW.md", "\n\n".join(review) + "\n")
    return "EVIDENCE.md and TO_REVIEW.md rebuilt", False


COMMANDS_WITH_INPUT = {"add-source": add_source, "add-evidence": add_evidence, "critique": critique,
                       "freeze-checklist": freeze_checklist, "sponsor-decide": sponsor_decide, "mark-key": mark_key}
COMMANDS_WITHOUT_INPUT = {"check": check, "render": render}


def main(arguments):
    """Run one command. Exit code 0 = fine, 1 = refused or nothing found."""
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8")
    command, words = (arguments[0], " ".join(arguments[1:])) if arguments else ("", "")
    try:
        if command == "find":
            message, failed = find(words)
        elif command in COMMANDS_WITHOUT_INPUT:
            message, failed = COMMANDS_WITHOUT_INPUT[command]()
        elif command in COMMANDS_WITH_INPUT:
            message, failed = COMMANDS_WITH_INPUT[command](json.load(sys.stdin))
        else:
            message, failed = __doc__, True
    except (RegistryError, json.JSONDecodeError) as error:
        message, failed = f"REFUSED: {error}", True
    except OSError as error:
        message, failed = f"COULD NOT CHECK (network or file problem, nothing stored): {error}", True
    print(message)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
