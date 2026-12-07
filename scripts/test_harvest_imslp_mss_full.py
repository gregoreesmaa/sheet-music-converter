#!/usr/bin/env python3
"""Unit tests for scripts/harvest_imslp_mss_full.py (CPU-only, offline)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import harvest_imslp_mss_full as hm


def test_strict_pd_vvv_gate() -> None:
    assert hm.is_strict_pd_vvv("|Copyright=Public Domain\n|Misc. Notes=Checked V/V/V")
    assert not hm.is_strict_pd_vvv("|Copyright=Non-PD US\n")
    assert not hm.is_strict_pd_vvv("|Copyright=Public Domain\n|Misc. Notes=Non-PD-EU")
    assert not hm.is_strict_pd_vvv("|Copyright=Public Domain\n|Misc. Notes=V/N/V")
    assert not hm.is_strict_pd_vvv("|Copyright=Public Domain\n|Misc. Notes=C/V/V")
    assert not hm.is_strict_pd_vvv("|Copyright=Creative Commons Attribution-NonCommercial 4.0")


def test_banned_archives_hard_rejected() -> None:
    banned_blocks = [
        "=== Manuscripts ===\n{{#fte:imslpfile|Copyright=Public Domain|Misc. Notes={{SBB|PPN12345678}} gallica.bnf.fr}}",
        "=== Manuscripts ===\n{{#fte:imslpfile|Copyright=Public Domain|Misc. Notes={{LoC|ihas.12345}} Morgan Library}}",
        "=== Manuscripts ===\n{{#fte:imslpfile|Copyright=Public Domain|Misc. Notes={{SBB|PPN12345678}} Bodleian Library}}",
        "=== Manuscripts ===\n{{#fte:imslpfile|Copyright=Public Domain|Misc. Notes={{SBB|PPN12345678}} InternetCulturale ICCU}}",
        "=== Manuscripts ===\n{{#fte:imslpfile|Copyright=Public Domain|Misc. Notes={{BSB|bsb00123456}} Biblioteca Nazionale di Napoli}}",
    ]
    for wt in banned_blocks:
        assert hm.parse_imslp_manuscript_files(wt) == []


def test_allowlisted_pdm_hosts_extracted() -> None:
    wt = """
=== Autograph Manuscripts ===
{{#fte:imslpfile
|Copyright=Public Domain
|Publisher Information=Autograph manuscript, 1892. {{Wienbibliothek|435712}}
|Misc. Notes=V/V/V {{SBB|PPN890577994}} {{BSB|bsb00147171}} {{SLUB|id416169740}} {{ONB|10031AC9}}
}}
"""
    rows = hm.parse_imslp_manuscript_files(wt)
    libs = {r["library"]: (r["upstream_id"], r["iiif_or_api_url"]) for r in rows}
    assert libs["Wienbibliothek"] == ("435712", "https://www.digital.wienbibliothek.at/i3f/v20/435712/manifest")
    assert libs["SBB"] == ("PPN890577994", "https://content.staatsbibliothek-berlin.de/dc/PPN890577994/manifest")
    assert libs["BSB"] == ("bsb00147171", "https://api.digitale-sammlungen.de/iiif/presentation/v2/bsb00147171/manifest")
    assert libs["SLUB"] == ("id416169740", "https://iiif.slub-dresden.de/iiif/2/id416169740/manifest.json")
    assert libs["ONB"] == ("10031AC9", "https://api.onb.ac.at/iiif/presentation/v3/manifest/10031AC9")


def test_programmatic_bsb_and_onb_rights_gates(tmp_path: Path) -> None:
    # BSB NoC-NC must be rejected
    bsb_bad = tmp_path / "bsb_bad.json"
    bsb_bad.write_text(
        json.dumps({
            "rights": "http://rightsstatements.org/vocab/NoC-NC/1.0/",
            "sequences": [{"canvases": [{"images": [{"resource": {"@id": "https://example.org/1.jpg"}}]}]}],
        }),
        encoding="utf-8",
    )
    urls, _, ok, reason = hm.verify_iiif_manifest_and_extract_canvases("http://unused", "BSB", manifest_cache_path=bsb_bad)
    assert not ok and reason == "bsb_not_pdm10" and urls == []

    # BSB PDM 1.0 must pass
    bsb_ok = tmp_path / "bsb_ok.json"
    bsb_ok.write_text(
        json.dumps({
            "rights": "https://creativecommons.org/publicdomain/mark/1.0/",
            "sequences": [{"canvases": [{"images": [{"resource": {"service": {"@id": "https://api.digitale-sammlungen.de/iiif/image/v2/bsb1_00001"}}}]}]}],
        }),
        encoding="utf-8",
    )
    urls, _, ok, reason = hm.verify_iiif_manifest_and_extract_canvases("http://unused", "BSB", manifest_cache_path=bsb_ok)
    assert ok and reason == "ok" and len(urls) == 1 and urls[0].endswith("/full/1536,/0/default.jpg")

    # ONB has_noc_nc=True must be rejected
    onb_bad = tmp_path / "onb_bad.json"
    onb_bad.write_text(
        json.dumps({
            "rights": "http://rightsstatements.org/vocab/NoC-NC/1.0/",
            "items": [{"items": [{"items": [{"body": {"id": "https://example.org/1.jpg"}}]}]}],
        }),
        encoding="utf-8",
    )
    urls, _, ok, reason = hm.verify_iiif_manifest_and_extract_canvases("http://unused", "ONB", manifest_cache_path=onb_bad)
    assert not ok and reason == "onb_has_noc_nc"

    # ONB has_noc_nc=False must pass
    onb_ok = tmp_path / "onb_ok.json"
    onb_ok.write_text(
        json.dumps({
            "rights": "https://creativecommons.org/publicdomain/mark/1.0/",
            "items": [{"items": [{"items": [{"body": {"service": [{"id": "https://iiif.onb.ac.at/images/10031AC9/001"}]}}]}]}],
        }),
        encoding="utf-8",
    )
    urls, _, ok, reason = hm.verify_iiif_manifest_and_extract_canvases("http://unused", "ONB", manifest_cache_path=onb_ok)
    assert ok and reason == "ok" and len(urls) == 1


def test_resolve_onb_manifest_url_uses_thread_session(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class _FakeResp:
        def __init__(self, url: str, text: str) -> None:
            self.url = url
            self.text = text

    class _FakeSession:
        def get(self, url: str, timeout: int = 20, allow_redirects: bool = True) -> _FakeResp:
            calls.append(url)
            if "alma.exlibrisgroup.com" in url:
                return _FakeResp(url, "<record>https://data.onb.ac.at/rep/10031AC9</record>")
            return _FakeResp("https://search.onb.ac.at/primo?docid=AC12345678", "<html>no direct manifest</html>")

    monkeypatch.setattr(hm, "_get_http_session", lambda: _FakeSession())
    resolved = hm.resolve_onb_manifest_url("http://data.onb.ac.at/rec/AL00123456")
    assert resolved == "https://api.onb.ac.at/iiif/presentation/v3/manifest/10031AC9"
    assert len(calls) == 2
