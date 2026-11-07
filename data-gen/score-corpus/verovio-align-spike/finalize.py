"""Finalize spike_report.json: append manual (visual) song verification,
blocker taxonomy, and determinism evidence. tmp+rename write."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "spike_report.json")
r = json.load(open(P, encoding="utf-8"))

r["manual_song_verification"] = {
    "method": "visual inspection of big500 render copies (dev-adjacent; "
              "gate page ds0372-2 itself is dev-probe, open; same bytes "
              "as gate clean)",
    "ds0372-1": "all 9 measures on one page: voice/piano systems mm 1-5 "
                "then mm 6-9 (second system head-labeled '6', final "
                "barline on m9)",
    "ds0372-2_dev_gate_page": "lyrics-only page (verses 7/8/10/11 text, "
                "overlaid verse variants): zero staves, zero bars. "
                "layout-staff's 2 'systems'/114 'barlines' there are "
                "text-line false groupings.",
    "verovio_vs_render_systems": "verovio [1-6],[7-9] vs render [1-5],[6-9]: "
                "system break does NOT coincide (off by one)",
    "bekern_slice_1_9": r["song"]["ds0372-1"]["bekern"],
    "ds0372-2_correct_ref": "EMPTY (0 bars): no measure span exists; the "
                "slice procedure cannot emit it — needs an empty-ref "
                "protocol branch, never a fabricated note ref",
}

r["blocker_taxonomy_dev"] = {
    "pagination_no_page_N": ["ds0198-2", "ds0364-3", "ds0366-3",
                             "ds0367-2", "ds0372-2", "ds0382-2"],
    "encoding_untypeable_rest_gap": ["ds0091-3", "ds0091-5", "ds0324-7"],
    "note": "3 of 9 dev-blocked pages are NOT alignment problems: bekern "
            "rejects the span (e.g. gap 0.166 at ds0091 m37/m59; gap 0.065 "
            "at ds0324 m67). Verovio pagination cannot fix these; they "
            "need bekern gap-fill/stale-span work.",
}

r["determinism"] = {
    "rerun": "ds0372 engraved twice (xmlIdChecksum=True): page_count, "
             "measure ordinals, and xml ids byte-identical (True)",
    "caveat": "byte-stability holds only for fixed verovio version "
              "(6.4.1) + recorded options + input; cross-version stability "
              "not tested",
}

r["meta"] = {"worker": "engrave_worker.py (subprocess only)",
             "verovio": "6.4.1",
             "options": {"scale": 100, "pageWidth": 2100,
                         "pageHeight": 2970, "header": "none",
                         "footer": "none", "xmlIdChecksum": True}}

tmp = P + ".tmp%d" % os.getpid()
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(r, f, indent=1)
os.replace(tmp, P)
print("finalized", P)
