"""Tests of the evidence registry: every trap in the research-swarm plan must be caught. No network."""

import importlib.util
import json
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_FOLDER = REPOSITORY_ROOT / ".claude" / "skills" / "evidence-registry" / "scripts"
QUOTE = "The filter bank approach reached 81.1 % accuracy in 12 participants"
ARTICLE = (f"<article><title>TITLE</title><body><p>{QUOTE} <xref ref-type=\"bibr\">29</xref> on unseen sessions, "
           f"while the drop was -30 % in the mu band.</p></body></article>")


def load_script(script_name):
    """Import a skill script by path (the .claude folder is not a Python package)."""
    module_spec = importlib.util.spec_from_file_location(script_name, SCRIPTS_FOLDER / f"{script_name}.py")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def crossref_work(title, year, family, **extra):
    return {"title": [title], "issued": {"date-parts": [[year]]}, "container-title": ["Journal"],
            "author": [{"family": family, "given": "Ann"}], **extra}


OFFICIAL_WORKS = {
    "10.1/ang": crossref_work("Filter bank patterns", 2008, "Ang"),
    "10.1/lee": crossref_work("Elbow decoding with filter banks", 2015, "Lee"),
    "10.1/ang2": crossref_work("Filter bank patterns again", 2012, "Ang"),
    "10.1/khan": crossref_work("EMG monitoring framework", 2026, "Khan"),
    "10.1/gone": crossref_work("A withdrawn study", 2011, "Moe", **{"updated-by": [{"type": "retraction"}]}),
    "10.1/pre": crossref_work("A preprint study", 2024, "Pre", type="posted-content"),
}


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """The registry on an empty folder, with a fake internet that knows only OFFICIAL_WORKS."""
    module = load_script("evidence")
    monkeypatch.setattr(module, "REFERENCES_FOLDER", tmp_path)

    def fake_http_get(url):
        if "crossref" in url:
            work = OFFICIAL_WORKS.get(url.split("/works/")[1])
            return json.dumps({"message": work}).encode() if work else None
        if "esearch" in url:
            return json.dumps({"esearchresult": {"idlist": [url.split("%22")[1]]}}).encode()
        if "efetch" in url:
            return ARTICLE.replace("TITLE", OFFICIAL_WORKS[url.split("&id=")[1]]["title"][0]).encode()
        return None

    monkeypatch.setattr(module, "http_get", fake_http_get)
    return module


def store_source(registry, doi, participants=12, **changes):
    work = OFFICIAL_WORKS.get(doi) or crossref_work("Unknown", 2000, "Nobody")
    entry = {"doi": doi, "title": work["title"][0], "year": work["issued"]["date-parts"][0][0],
             "authors": [work["author"][0]["family"]], "type": "peer-reviewed", "participants": participants}
    message, _ = registry.add_source({**entry, **changes})
    return message


def store_quote(registry, source_id, claim_id=None, **changes):
    entry = {"question": "EEG-Q01", "claim": "Filter banks help", "claim_type": "ACCURACY", "source_id": source_id,
             "quote": QUOTE, "section": "Results", "verdict": "SUPPORTS", "task": "real-one-arm",
             "data_name": f"own recordings {'first' if source_id == 'S001' else 'second'} study", "reason": "same task",
             "difference_from_our_setup": "2 classes", "claim_id": claim_id}
    return registry.add_evidence({**entry, **changes})


def checklist_items():
    return [{"id": "H1", "failure": "needs 64 channels", "check": "channel count", "pass": "16", "fail": "more",
             "severity": "BLOCKING", "would_rule_out": "studies with many channels", "sponsor": "keep"},
            {"id": "N1", "failure": "chance level hidden", "check": "chance stated", "pass": "yes", "fail": "no",
             "severity": "BLOCKING", "would_rule_out": "nothing"}]


def freeze(registry, items=None):
    return registry.freeze_checklist({"question": "EEG-Q01", "text": "Do filter banks help?",
                                      "items": items or checklist_items(), "sponsor_words": "ok, keep H1"})


def review(registry, claim_id="EEG-E001", objection="NO OBJECTION", **results):
    answers = {item_id: {"result": result, "evidence": "S001"}
               for item_id, result in {"H1": "PASS", "N1": "PASS", **results}.items() if result}
    return registry.critique({"claim_id": claim_id, "objection": objection, "reason": "checked",
                              "opposing_search": "none found", "answers": answers, "loss_if_dropped": "the method"})


def status_of(registry, claim_id="EEG-E001"):
    return registry.claim_status(registry.read_records("evidence.jsonl")[claim_id],
                                 registry.read_records("sources.jsonl"))


@pytest.fixture
def verified(registry):
    """One claim with two independent sources, a frozen checklist and a clean review."""
    store_source(registry, "10.1/ang")
    store_source(registry, "10.1/lee")
    store_quote(registry, "S001")
    store_quote(registry, "S002", "EEG-E001", task="imagined")
    freeze(registry)
    review(registry)
    return registry


def test_two_independent_reviewed_sources_are_verified(verified):
    assert status_of(verified) == ("VERIFIED", [])
    assert verified.check() == ("2 sources, 1 claims: 1 VERIFIED\nOK", False)


# ── Traps: sources ───────────────────────────────────────────────────────────

def test_invented_doi_is_refused(registry):
    assert "DOI not found" in store_source(registry, "10.1/invented")
    assert registry.read_records("sources.jsonl") == {}


@pytest.mark.parametrize("changes, reason", [({"year": 2024}, "year 2024 does not match"),
                                             ({"title": "Something else entirely"}, "title does not match"),
                                             ({"authors": ["Smith"]}, "first author does not match")])
def test_wrong_citation_is_refused_and_shows_the_official_record(registry, changes, reason):
    message = store_source(registry, "10.1/khan", **changes)
    assert reason in message and "2026" in message


def test_network_failure_stores_nothing(registry, monkeypatch):
    def broken_http_get(url):
        raise TimeoutError("timed out")
    monkeypatch.setattr(registry, "http_get", broken_http_get)
    assert "REFUSED" in store_source(registry, "10.1/ang")
    assert registry.read_records("sources.jsonl") == {}


def test_same_doi_keeps_its_id(registry):
    store_source(registry, "10.1/ang")
    store_source(registry, "10.1/ang")
    assert list(registry.read_records("sources.jsonl")) == ["S001"]


def test_author_written_in_one_field_is_the_same_person(registry):
    assert registry.author_key("Kai Keng Ang", "") == registry.author_key("Ang", "Kai Keng") == "angk"


def test_retracted_paper_never_counts(registry):
    assert "RETRACTED" in store_source(registry, "10.1/gone")
    store_quote(registry, "S001")
    assert status_of(registry)[0] == "REJECTED"


def test_text_of_another_paper_is_never_stored(registry, monkeypatch):
    """Found on 2026-12-25: PubMed Central returned a paper that only cites the DOI we asked for."""
    known_http_get = registry.http_get
    monkeypatch.setattr(registry, "http_get", lambda url: ARTICLE.replace("TITLE", "A paper that cites it").encode()
                        if "efetch" in url else known_http_get(url))
    assert "not opened" in store_source(registry, "10.1/ang")
    with pytest.raises(registry.RegistryError, match="no stored text"):
        store_quote(registry, "S001")


def test_windows_line_endings_are_not_reported_as_a_change(registry, monkeypatch):
    """Found on 2026-12-26: pdftotext on Windows writes CRLF, so every PDF text looked edited."""
    (registry.REFERENCES_FOLDER / "paper.pdf").write_bytes(b"%PDF")
    monkeypatch.setattr(registry, "pdf_to_text", lambda pdf_path: "Filter bank patterns\r\n" + QUOTE + "\r\n")
    assert "full text" in store_source(registry, "10.1/ang", pdf_file="paper.pdf")
    message, has_problems = registry.check()
    assert not has_problems, message


def test_pdf_outside_the_references_folder_is_not_read(registry):
    with pytest.raises(registry.RegistryError):
        registry.fetch_text({"pdf_file": "../secret.pdf"})


# ── Traps: quotes ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("quote, is_found", [
    (QUOTE, True),
    (QUOTE.replace("filter bank", "filter-\nbank") + " [29] on unseen sessions", True),
    (QUOTE.replace("81.1", "87.1"), False),
    ("while the drop was -30 % in the mu band", True),
    ("while the drop was 30 % in the mu band", False)])
def test_quote_must_match_word_for_word(registry, quote, is_found):
    assert registry.quote_in_text(quote, registry.strip_markup(ARTICLE)) is is_found


def test_changed_number_gives_rejected(registry):
    store_source(registry, "10.1/ang")
    message, failed = store_quote(registry, "S001", quote=QUOTE.replace("81.1", "91.1"))
    assert failed and "QUOTE NOT FOUND" in message
    assert status_of(registry)[0] == "REJECTED"


# ── Traps: what counts as VERIFIED ───────────────────────────────────────────

@pytest.mark.parametrize("second_doi, changes, reason", [
    ("10.1/ang2", {}, "fewer than 2 independent"),
    ("10.1/lee", {"data_name": "own recordings first study"}, "fewer than 2 independent"),
    ("10.1/lee", {"task": "left-right-hand"}, "fewer than 2 independent"),
    ("10.1/pre", {}, "not counted"),
    ("10.1/lee", {"verdict": "CONTRADICTS"}, "sources disagree")])
def test_weak_second_source_goes_to_review(registry, second_doi, changes, reason):
    store_source(registry, "10.1/ang")
    store_source(registry, second_doi)
    store_quote(registry, "S001")
    store_quote(registry, "S002", "EEG-E001", **changes)
    freeze(registry)
    review(registry)
    status, reasons = status_of(registry)
    assert status == "TO REVIEW" and any(reason in text for text in reasons)


def test_two_small_studies_are_not_enough(registry):
    store_source(registry, "10.1/ang", 5)
    store_source(registry, "10.1/lee", 9)
    store_quote(registry, "S001")
    store_quote(registry, "S002", "EEG-E001")
    freeze(registry)
    review(registry)
    assert status_of(registry) == ("TO REVIEW", ["only studies with fewer than 10 or unknown participants"])


def test_imagined_movement_alone_does_not_prove_accuracy(registry):
    store_source(registry, "10.1/ang")
    store_source(registry, "10.1/lee")
    store_quote(registry, "S001", task="imagined")
    store_quote(registry, "S002", "EEG-E001", task="imagined")
    freeze(registry)
    review(registry)
    assert status_of(registry) == ("TO REVIEW", ["no study with real one-arm movement"])


# ── Traps: checklist, critic and Sponsor ─────────────────────────────────────

def test_restricting_item_needs_the_sponsor(registry):
    items = checklist_items()
    del items[0]["sponsor"]
    with pytest.raises(registry.RegistryError, match="Sponsor must decide"):
        freeze(registry, items)


def test_checklist_changed_after_freezing_blocks_verified(verified):
    checklist_path = verified.REFERENCES_FOLDER / "checklists" / "EEG-Q01.json"
    checklist_path.write_text(checklist_path.read_text(encoding="utf-8").replace("needs 64", "needs 32"),
                              encoding="utf-8")
    assert status_of(verified) == ("TO REVIEW", ["checklist EEG-Q01 was changed after freezing"])
    assert verified.check()[1] is True


def test_reopened_checklist_keeps_the_old_version(verified):
    freeze(verified)
    assert (verified.REFERENCES_FOLDER / "checklists" / "EEG-Q01.v1.json").exists()
    assert verified.read_checklist("EEG-Q01")["version"] == 2


@pytest.mark.parametrize("result, shown", [(None, "no answer"), ("CANNOT TELL", "CANNOT TELL"), ("FAIL", "FAIL")])
def test_open_checklist_item_blocks_verified(verified, result, shown):
    review(verified, H1=result)
    assert status_of(verified) == ("TO REVIEW", [f"checklist H1: {shown}"])


@pytest.mark.parametrize("sponsor_choice", ["caution", "remove"])
def test_softened_or_removed_item_no_longer_blocks(verified, sponsor_choice):
    items = checklist_items()
    items[0]["sponsor"] = sponsor_choice
    freeze(verified, items)
    review(verified, H1="FAIL")
    assert status_of(verified)[0] == "VERIFIED"


def test_blocking_objection_waits_for_the_sponsor_and_keep_is_not_verified(verified):
    review(verified, objection="BLOCKING")
    assert status_of(verified) == ("TO REVIEW", ["blocking objection by the critic"])
    verified.sponsor_decide({"claim_id": "EEG-E001", "decision": "keep", "reason": "I need it", "sponsor_words": "keep"})
    assert status_of(verified)[0] == "KEPT BY SPONSOR"


def test_new_evidence_makes_the_review_out_of_date(verified):
    store_quote(verified, "S001", "EEG-E001")
    assert status_of(verified) == ("TO REVIEW", ["not yet reviewed by the critic"])


def test_key_source_label_only_after_mark_key(registry):
    store_source(registry, "10.1/ang", 5)
    store_quote(registry, "S001")
    assert status_of(registry)[0] == "TO REVIEW"
    registry.mark_key({"source_id": "S001", "sponsor_words": "my key paper"})
    assert status_of(registry)[0] == "KEY SOURCE"


# ── Finding it again ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("words", ["EEG-E001", "eeg-e001", "filter banks help", "S001", "bank 81.1 participants"])
def test_find_returns_quote_and_link(verified, words):
    message, failed = verified.find(words)
    assert not failed and QUOTE in message and "https://doi.org/10.1/ang" in message


def test_find_searches_stored_texts_and_reports_nothing_honestly(verified):
    assert "IN STORED TEXTS" in verified.find("unseen sessions")[0]
    assert verified.find("zebra crossing") == ("nothing found for: zebra crossing", True)


def test_render_separates_verified_from_review(verified):
    store_quote(verified, "S001", claim="A second claim")
    verified.render()
    evidence_page = (verified.REFERENCES_FOLDER / "EVIDENCE.md").read_text(encoding="utf-8")
    review_page = (verified.REFERENCES_FOLDER / "TO_REVIEW.md").read_text(encoding="utf-8")
    assert "EEG-E001" in evidence_page and "EEG-E002" not in evidence_page
    assert "EEG-E002" in review_page and "EEG-E001" not in review_page


# ── Shell guard of the agents ────────────────────────────────────────────────

SCRIPT_CALL = "python .claude/skills/evidence-registry/scripts/evidence.py"


@pytest.mark.parametrize("shell_command, is_allowed", [
    (f"{SCRIPT_CALL} find \"mu band\"", True),
    (f"{SCRIPT_CALL} add-evidence <<'JSON'\n{{\"quote\": \"a; b && $(c) | 'd'\"}}\nJSON", True),
    (f"{SCRIPT_CALL} freeze-checklist <<'JSON'\n{{}}\nJSON", False),
    (f"{SCRIPT_CALL} sponsor-decide <<'JSON'\n{{}}\nJSON", False),
    (f"{SCRIPT_CALL} find x; echo injected", False),
    (f"{SCRIPT_CALL} find $(echo injected)", False),
    (f"{SCRIPT_CALL} find x > MASTERPLAN.md", False),
    (f"{SCRIPT_CALL} find x\necho injected", False),
    (f"{SCRIPT_CALL} add-evidence <<'JSON'\n{{}}\nJSON\necho injected\nJSON", False),
    (f"{SCRIPT_CALL} add-evidence <<JSON\n$(echo injected)\nJSON", False),
    ("cat MASTERPLAN.md", False)])
def test_agents_can_only_run_their_registry_commands(shell_command, is_allowed):
    guard = load_script("guard_agent_bash")
    assert guard.is_allowed(shell_command, ["find", "add-evidence"]) is is_allowed
