#!/usr/bin/env node
import assert from "node:assert/strict";
import {
  planTwoModeBands,
  slicePrevStateForBand,
  stitchModeABands,
  stitchModeBBands,
  stitchBandBekernStreams,
} from "./band_tiler.js";

function countStavesInSystem(stream) {
  const toks = stream.trim().split(/\s+/).filter(Boolean);
  let count = 0;
  for (const t of toks) {
    if (["bar", "bar-double", "bar-light-heavy", "bar-repeat-right", "<staff>"].includes(t)) {
      break;
    }
    if (t.startsWith("clef-")) count += 1;
  }
  return count;
}

function countSystems(stream) {
  const toks = stream.trim().split(/\s+/).filter(Boolean);
  if (toks.length === 0) return 0;
  return toks.filter((t) => t === "<sys>").length + 1;
}

// Test 1: Pre-band gutter partitioning (solo + 24-staff conductor)
{
  const soloCenters = [200, 420, 640, 860];
  const planSolo = planTwoModeBands(
    { height: 2200, width: 1600, leftBarlineInk: [false, false, false] },
    soloCenters,
    12.0,
    { maxBandH: 1280 }
  );
  assert.equal(planSolo.systems.length, 4);
  assert.ok(planSolo.bands.every((b) => b.mode === "mode_b"));

  const condCenters = Array.from({ length: 24 }, (_, i) => 140 + i * 110);
  const plan24 = planTwoModeBands(
    { height: 2900, width: 2000, leftBarlineInk: Array(23).fill(true) },
    condCenters,
    10.0,
    { maxBandH: 1280, stavesPerBand: 9, overlapStaves: 1 }
  );
  assert.equal(plan24.systems.length, 1);
  assert.equal(plan24.systems[0].mode, "mode_a");
  assert.ok(plan24.bands.length >= 3);
  assert.equal(plan24.bands[0].staffStart, 0);
  assert.equal(plan24.bands[plan24.bands.length - 1].staffEnd, 24);
}

// Test 2: Page-2+ <prev_state> band slice
{
  const ps = "<prev_state> clef-G-2 key-1 time-3-4 <staff> clef-F-4 key-1 <staff> clef-C-3 key-1 </prev_state>";
  const sliced = slicePrevStateForBand(ps, 1, 3, "time-3-4");
  assert.ok(sliced.startsWith("<prev_state>") && sliced.endsWith("</prev_state>"));
  assert.ok(!sliced.includes("clef-G-2"));
  assert.ok(sliced.includes("clef-F-4") && sliced.includes("clef-C-3"));
  assert.ok(sliced.includes("time-3-4"));
}

// Test 3: Review Focus #3 — 24-staff Mode-A (Measure-1 beat-0 Largo + overlap L3 prune)
{
  function makeModeABand(staffStart, staffEnd, opts = {}) {
    const nSt = staffEnd - staffStart;
    const toks = ["<schema:full>"];
    for (let sLocal = 0; sLocal < nSt; sLocal++) {
      const sGlob = staffStart + sLocal;
      if (sGlob === 7) {
        toks.push("<group>", "brace", "<part>", "<staff-def>", "lines-5", "clef-G-2", "key0", "time-4-4");
      } else if (sGlob === 8 && opts.bisectedBrace) {
        toks.push("<part>", "<staff-def>", "lines-5", "clef-F-4", "key0", "time-4-4");
      } else {
        toks.push("<part>", "<staff-def>", "lines-5", "clef-G-2", "key0", "time-4-4");
      }
    }
    const caXy = toks.map(() => [0.05, 0.5, 0.01, 0.01]);
    for (let mIdx = 0; mIdx < 2; mIdx++) {
      const mX = mIdx === 0 ? 0.25 : 0.65;
      for (let sLocal = 0; sLocal < nSt; sLocal++) {
        if (sLocal > 0) {
          toks.push("<staff>");
          caXy.push([mX, 0.5, 0.01, 0.01]);
        }
        const sGlob = staffStart + sLocal;
        if (mIdx === 0 && sLocal === 0 && opts.extraHallucinatedNoteOnFirstStaff) {
          toks.push("quarter", "C", "4", "quarter", "D", "4");
          for (let k = 0; k < 3; k++) caXy.push([mX, 0.5, 0.01, 0.01]);
          for (let k = 0; k < 3; k++) caXy.push([mX + 0.08, 0.5, 0.01, 0.01]);
        } else {
          const pitch = sGlob % 2 === 0 ? "C" : "E";
          toks.push("whole", pitch, "4");
          for (let k = 0; k < 3; k++) caXy.push([mX, 0.5, 0.01, 0.01]);
        }
      }
      toks.push("bar");
      caXy.push([mX + 0.25, 0.5, 0.01, 0.01]);
    }
    if (opts.extraHallucinatedNoteOnFirstStaff) {
      toks.push("<sys_lyr>", "v=1", "GHOST", "@0", "DUP", "@1", "</text_span>");
      for (let k = 0; k < 7; k++) caXy.push([0.25, 0.5, 0.01, 0.01]);
    } else if (staffStart === 0) {
      toks.push("<sys_lyr>", "v=1", "Sop", "@0", "</text_span>");
      for (let k = 0; k < 5; k++) caXy.push([0.25, 0.5, 0.01, 0.01]);
    } else if (staffStart === 16) {
      toks.push("<sys_lyr>", "v=1", "Ten", "@1", "</text_span>");
      for (let k = 0; k < 5; k++) caXy.push([0.25, 0.5, 0.01, 0.01]);
    }
    if (opts.includeLargoBeat0) {
      toks.push("<tempo>", "Largo", "@0", "</text_span>");
      for (let k = 0; k < 4; k++) caXy.push([0.20, 0.1, 0.01, 0.01]);
    }
    return {
      tokens: toks,
      caXyStats: caXy,
      staffStart,
      staffEnd,
      bisectedBrace: Boolean(opts.bisectedBrace),
    };
  }

  const bands24 = [
    makeModeABand(0, 9, { includeLargoBeat0: true }),
    makeModeABand(8, 17, { extraHallucinatedNoteOnFirstStaff: true, includeLargoBeat0: true, bisectedBrace: true }),
    makeModeABand(16, 24, { includeLargoBeat0: true }),
  ];
  const stitchedA = stitchModeABands(bands24);
  assert.equal(countStavesInSystem(stitchedA), 24);
  assert.equal(stitchedA.split("Largo").length - 1, 1);
  assert.ok(stitchedA.includes("<tempo> Largo </text_span>"));
  assert.ok(!stitchedA.includes("GHOST") && !stitchedA.includes("DUP"));
  assert.ok(stitchedA.includes("Sop @0"));
  assert.ok(stitchedA.includes("Ten @17"));
}

// Test 4: Review Focus #3 — 2x12-staff Mode-B strophic ostinato with 0 deletions
{
  const ostinato =
    "<part> <staff-def> lines-5 clef-G-2 key0 time-4-4 " +
    "quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar " +
    "quarter G 4 quarter A 4 quarter B 4 quarter C 5 bar";
  const toks = ostinato.split(/\s+/);
  const bandsStrophic = [
    {
      tokens: ["<schema:full>", ...toks],
      y0: 0,
      y1: 1220,
      caXyStats: Array(1 + toks.length).fill([0.5, 0.25, 0.01, 0.05]),
      pageH: 2400,
    },
    {
      tokens: ["<schema:full>", ...toks],
      y0: 1150,
      y1: 2400,
      caXyStats: Array(1 + toks.length).fill([0.5, 0.75, 0.01, 0.05]),
      pageH: 2400,
    },
  ];
  const stitchedB = stitchModeBBands(bandsStrophic);
  assert.equal(countSystems(stitchedB), 2);
}

// Test 5: Mode-A DP 1 -> 2 bar split with tie-split @i remap
{
  const b0 = {
    tokens: (
      "<schema:full> " +
      "<part> <staff-def> lines-5 clef-G-2 key0 time-4-4 " +
      "<part> <staff-def> lines-5 clef-F-4 key0 time-4-4 " +
      "whole C 4 <staff> whole A 3 bar " +
      "whole D 4 <staff> whole B 3 bar"
    ).split(/\s+/),
    staffStart: 0,
    staffEnd: 2,
  };
  const b1 = {
    tokens: (
      "<schema:full> " +
      "<part> <staff-def> lines-5 clef-F-4 key0 time-4-4 " +
      "<part> <staff-def> lines-5 clef-F-4 key0 time-4-4 " +
      "whole A 3 whole B 3 <staff> half C 3 whole E 3 half G 3 bar " +
      "<sys_lyr> v=1 tail @4 </text_span>"
    ).split(/\s+/),
    staffStart: 1,
    staffEnd: 3,
  };
  const stitched = stitchModeABands([b0, b1]);
  assert.equal(stitched.split(/\s+/).filter((t) => t === "bar").length, 2);
  assert.ok(stitched.includes("tie-start") && stitched.includes("tie-stop"));
  assert.ok(stitched.includes("tail @7"));
}

console.log("web/test_band_tiler.mjs: ALL 5 TESTS PASSED");
