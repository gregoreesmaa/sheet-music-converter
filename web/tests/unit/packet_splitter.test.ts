import { describe, it, expect, vi } from 'vitest';
import {
  computeTitleRoiSimilarity,
  arePartLabelsSame,
  splitAndStitchPacketPages,
  computeSplitF1,
} from '../../packet_splitter.js';

function makeFeature(seed: number, dim = 32): Float32Array {
  let s = seed >>> 0;
  const next = () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return (s / 4294967296) * 2 - 1;
  };
  const arr = new Float32Array(dim);
  let norm = 0;
  for (let i = 0; i < dim; i++) {
    arr[i] = next();
    norm += arr[i] * arr[i];
  }
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < dim; i++) arr[i] /= norm;
  return arr;
}

function makePerturbedFeature(base: Float32Array, noise = 0.08, seed = 99): Float32Array {
  const n = makeFeature(seed, base.length);
  const arr = new Float32Array(base.length);
  let norm = 0;
  for (let i = 0; i < base.length; i++) {
    arr[i] = base[i] + noise * n[i];
    norm += arr[i] * arr[i];
  }
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < base.length; i++) arr[i] /= norm;
  return arr;
}

function makeOrthogonalFeature(dim = 32, activeIdx = 0): Float32Array {
  const arr = new Float32Array(dim);
  arr[activeIdx % dim] = 1;
  return arr;
}

interface P3Tensor {
  data: Float32Array;
  channels: number;
  height: number;
  width: number;
}

function makeP3Pattern(
  width = 32,
  height = 16,
  channels = 2,
  paintFn?: (ch: number, y: number, x: number) => number,
): P3Tensor {
  const data = new Float32Array(channels * height * width);
  for (let ch = 0; ch < channels; ch++) {
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        data[(ch * height + y) * width + x] = paintFn ? paintFn(ch, y, x) : 0;
      }
    }
  }
  return { data, channels, height, width };
}

describe('computeTitleRoiSimilarity', () => {
  it('computes P3 ROI cosine similarity with +/-1 spatial shift alignment', () => {
    const p3A = makeP3Pattern(32, 16, 2, (ch, y, x) => {
      return y >= 2 && y <= 5 && x >= 8 && x <= 20 ? ch + 1 : 0;
    });
    // Shifted by (-1, -1) in grid coordinates so dx=+1, dy=+1 maximizes alignment
    const p3B = makeP3Pattern(32, 16, 2, (ch, y, x) => {
      return y >= 1 && y <= 4 && x >= 7 && x <= 19 ? ch + 1 : 0;
    });

    const pageA = {
      p3: p3A,
      title_bbox: [0.25, 0.125, 0.65, 0.375],
    };
    const pageB = {
      p3: p3B,
      prose_boxes: [{ cls: 'title', bbox: [0.25, 0.125, 0.65, 0.375], conf: 0.9 }],
    };

    const sim = computeTitleRoiSimilarity(pageA, pageB);
    expect(sim).not.toBeNull();
    expect(sim!).toBeGreaterThan(0.95);
  });

  it('picks the highest-confidence title box and returns 0 for zero-norm P3 tensors', () => {
    const zeroP3 = makeP3Pattern(16, 8, 1);
    const pageA = {
      p3: zeroP3,
      prose_boxes: [
        { cls: 'other', bbox: [0, 0, 1, 1], conf: 0.99 },
        { cls: 'title', bbox: [0.1, 0.1, 0.5, 0.3] },
        { cls: 'title', bbox: [0.2, 0.1, 0.8, 0.3], conf: 0.8 },
        { cls: 'title', bbox: [0.1, 0.1, 0.4, 0.2], conf: 0.5 },
      ],
    };
    const pageB = {
      p3: zeroP3,
      title_bbox: [0.2, 0.1, 0.8, 0.3],
    };
    expect(computeTitleRoiSimilarity(pageA, pageB)).toBe(0);
  });

  it('falls back to title_feature cosine when P3 or bbox is absent', () => {
    const f1 = makeOrthogonalFeature(16, 0);
    const f2 = makeOrthogonalFeature(16, 1);
    expect(computeTitleRoiSimilarity({ title_feature: f1 }, { title_feature: f1 })).toBeCloseTo(1.0, 5);
    expect(computeTitleRoiSimilarity({ title_feature: f1 }, { title_feature: f2 })).toBeCloseTo(0.0, 5);
  });

  it('handles different feature lengths and returns null when unavailable', () => {
    const fShort = new Float32Array([1, 0]);
    const fLong = new Float32Array([1, 0, 1, 1]);
    expect(computeTitleRoiSimilarity({ title_feature: fShort }, { title_feature: fLong })).toBeCloseTo(1.0, 5);
    expect(computeTitleRoiSimilarity(null, undefined)).toBeNull();
    expect(computeTitleRoiSimilarity({ title_feature: fShort }, {})).toBeNull();
  });
});

describe('arePartLabelsSame', () => {
  it('matches identical or whitespace/case-normalized part_label_text and part_name', () => {
    expect(arePartLabelsSame({ part_label_text: '  Flute   1 ' }, { part_name: 'flute 1' })).toBe(true);
    expect(arePartLabelsSame({ part_label_text: 'Oboe' }, { part_label_text: 'Oboe' })).toBe(true);
  });

  it('uses prose_boxes part_label text when conf >= 0.7 and ignores low-confidence boxes', () => {
    const pA = { prose_boxes: [{ cls: 'part_label', text: 'Clarinet 1', conf: 0.75, bbox: [0, 0, 0.2, 0.1] }] };
    const pB = { prose_boxes: [{ cls: 'part_label', text: 'Clarinet 1', conf: 0.85, bbox: [0, 0, 0.2, 0.1] }] };
    const pLow = { prose_boxes: [{ cls: 'part_label', text: 'Clarinet 1', conf: 0.65, bbox: [0, 0, 0.2, 0.1] }] };

    expect(arePartLabelsSame(pA, pB)).toBe(true);
    expect(arePartLabelsSame(pA, pLow)).toBeNull();
  });

  it('rejects distinct trailing Arabic or Roman numerals while allowing small OCR typos', () => {
    expect(arePartLabelsSame({ part_label_text: 'Horn 1' }, { part_label_text: 'Horn 2' })).toBe(false);
    expect(arePartLabelsSame({ part_label_text: 'Violin I' }, { part_label_text: 'Violin II' })).toBe(false);
    // Same trailing number -> falls through to Levenshtein <= 0.2
    expect(arePartLabelsSame({ part_label_text: 'Clarinet 1' }, { part_label_text: 'Clarinets 1' })).toBe(true);
    expect(arePartLabelsSame({ part_label_text: 'Flute' }, { part_label_text: 'Bassoon' })).toBe(false);
    // Empty trimmed text vs non-empty exercises empty-string levenshtein base cases
    expect(arePartLabelsSame({ part_label_text: '   ' }, { part_label_text: 'Oboe' })).toBe(false);
    expect(arePartLabelsSame({ part_label_text: 'Oboe' }, { part_label_text: '   ' })).toBe(false);
  });

  it('compares P3 part_label ROIs with trailing 2x weighting when text is absent', () => {
    const p3Same = makeP3Pattern(32, 16, 1, (_c, _y, x) => (x < 12 ? 1 : 0));
    // Strong difference in trailing quarter (ox >= 12 -> 2x weighted!)
    const p3DiffTail = makeP3Pattern(32, 16, 1, (_c, _y, x) => (x < 12 ? 0 : 1));
    const box = [{ cls: 'part_label', conf: 0.9, bbox: [0.0, 0.0, 0.5, 0.25] }];

    expect(arePartLabelsSame({ p3: p3Same, prose_boxes: box }, { p3: p3Same, prose_boxes: box })).toBe(true);
    expect(arePartLabelsSame({ p3: p3Same, prose_boxes: box }, { p3: p3DiffTail, prose_boxes: box })).toBe(false);
  });

  it('falls back to part_label_feature cosine and returns null if missing', () => {
    const f1 = makeOrthogonalFeature(8, 0);
    const f2 = makeOrthogonalFeature(8, 1);
    expect(arePartLabelsSame({ part_label_feature: f1 }, { part_label_feature: f1 })).toBe(true);
    expect(arePartLabelsSame({ part_label_feature: f1 }, { part_label_feature: f2 })).toBe(false);
    expect(arePartLabelsSame({}, {})).toBeNull();
  });
});

describe('splitAndStitchPacketPages', () => {
  it('returns empty documents list for empty input', async () => {
    expect(await splitAndStitchPacketPages([])).toEqual({ documents: [] });
  });

  it('handles packets containing only non-music / blank pages as non_music_only', async () => {
    const res = await splitAndStitchPacketPages([
      { staff_count: 0 },
      { staff_count: 0, pdf_text_lines: ['Program Notes'] },
    ]);
    expect(res.documents).toHaveLength(1);
    expect(res.documents[0]).toMatchObject({
      document_index: 0,
      work_group_id: 0,
      split_reason: 'non_music_only',
      page_range: [0, 1],
      back_matter_pages: [0, 1],
      is_music_score: false,
    });
    // Ensure internal _-prefixed properties are stripped
    expect(Object.keys(res.documents[0]).some((k) => k.startsWith('_'))).toBe(false);
  });

  it('classifies digital tacet pages (ignoring prose sentences with tacet) and scanned tacet pages across blank/active contexts', async () => {
    const tA = makeOrthogonalFeature(16, 0);
    const tB = makeOrthogonalFeature(16, 1);

    const pages = [
      // Page 0: Prose non-tacet cover with sentence containing "tacet" (> 6 words with ". ")
      {
        staff_count: 0,
        pdf_text_lines: ['', 'Note. Players should observe tacet markings throughout the slow movement.'],
        prose_boxes: [{ cls: 'title', bbox: [0.2, 0.2, 0.8, 0.3], conf: 0.9 }],
        title_feature: tA,
      },
      // Page 1: Music page for Violin 1 (first document, uses pending cover Page 0)
      {
        staff_count: 4,
        sp_px: 12,
        sys1_y0: 0.2,
        part_label_text: 'Violin 1',
        has_opening_bar1_time: true,
        measure_count: 10,
        ocr_regions: [{ cls: 'dir', text: 'Allegro' }],
        flagged_measures: [{ measure: 3, actual_beats: 5, expected_beats: 4, flags: ['overfill'] }],
        mscz_warnings: [{ measure: 4, actual_beats: 3, expected_beats: 4 }],
      },
      // Page 2: Non-music interior prose page (title in footer yc >= 0.65 so NOT cover signal)
      {
        staff_count: 0,
        prose_boxes: [{ cls: 'title', bbox: [0.2, 0.8, 0.8, 0.9], conf: 0.9 }],
      },
      // Page 3: Internal digital TACET without explicit part label (flushes Page 2 into interior_prose_pages)
      {
        staff_count: 0,
        pdf_text_lines: ['II. Largo', 'TACET'],
      },
      // Page 4: Another Violin 1 music page (continuation after internal tacet)
      {
        staff_count: 4,
        sp_px: 12,
        sys1_y0: 0.1,
        part_label_text: 'Violin 1',
        has_opening_bar1_time: false,
        measure_count: 8,
        flagged_measures: [{}],
        mscz_warnings: [{}],
      },
      // Page 5: Interior prose page before a standalone tacet_part (flushed to activeDoc.interior_prose_pages)
      {
        staff_count: 0,
        pdf_text_lines: ['Blank divider'],
      },
      // Page 6: Standalone scanned tacet for Viola (different work title tB -> new work_group_id)
      // Followed by blank page 7 then music page 8 (same label Viola? Let's make page 8 Cello so sameNext === false!)
      {
        staff_count: 0,
        prose_boxes: [
          { cls: 'part_label', bbox: [0.05, 0.05, 0.2, 0.1], conf: 0.9, text: 'Viola' },
          { cls: 'verbal_directive_comment', bbox: [0.3, 0.45, 0.7, 0.55], conf: 0.85 },
          { cls: 'title', bbox: [0.2, 0.05, 0.8, 0.12], conf: 0.9 },
        ],
        title_feature: tB,
      },
      // Page 7: Blank page between scanned tacet and next part
      { staff_count: 0 },
      // Page 8: Music page for Cello (no activeDoc since Page 6 reset activeDoc=null; Page 7 is cover_pages for Cello)
      {
        staff_count: 4,
        sp_px: 12,
        sys1_y0: 0.22,
        part_label_text: 'Cello',
        prose_boxes: [{ cls: 'title', bbox: [0.2, 0.05, 0.8, 0.12], conf: 0.9 }],
        title_feature: tB,
        tokens: ['clef-F-4', 'bar-rest', 'time-3-4', 'bar'],
        measure_count: 12,
      },
    ];

    const res = await splitAndStitchPacketPages(pages);
    expect(res.documents).toHaveLength(3);

    const d0 = res.documents[0];
    expect(d0.split_reason).toBe('first_document');
    expect(d0.work_group_id).toBe(0);
    expect(d0.cover_pages).toEqual([0]);
    expect(d0.interior_prose_pages).toEqual([2, 3, 5]);
    expect(d0.page_range).toEqual([1, 5]);
    expect(d0.ocr_regions).toEqual([{ cls: 'dir', text: 'Allegro', page_index: 1 }]);
    expect(d0.flagged_measures).toHaveLength(4);
    expect(d0.flagged_measures[0]).toMatchObject({ page_index: 1, measure: 3, part_id: 'P1' });
    expect(d0.flagged_measures[1]).toMatchObject({
      page_index: 1,
      measure: 4,
      confidence: 1,
      flags: ['printed_meter_mismatch'],
    });
    // Page 4 measure offset = 10
    expect(d0.flagged_measures[2]).toMatchObject({ page_index: 4, measure: 10 });
    expect(d0.flagged_measures[3]).toMatchObject({ page_index: 4, measure: 10 });

    const d1 = res.documents[1];
    expect(d1.split_reason).toBe('tacet_part');
    expect(d1.work_group_id).toBe(1);
    expect(d1.is_music_score).toBe(false);
    expect(d1.part_label).toBe('Viola');
    expect(d1.cover_pages).toEqual([]);

    const d2 = res.documents[2];
    expect(d2.work_group_id).toBe(2);
    expect(d2.split_reason).toBe('new_work');
    expect(d2.cover_pages).toEqual([7]);
    expect(d2.part_label).toBe('Cello');
  });

  it('handles scanned tacet candidate variants: EOF, activeDoc same-part internal tacet, and non-tacet cover before same-part music', async () => {
    const pages = [
      // Page 0: Scanned tacet-like layout for Bassoon, followed immediately by Bassoon music (no activeDoc -> NOT tacet, becomes cover!)
      {
        staff_count: 0,
        prose_boxes: [
          { cls: 'part_label', bbox: [0.05, 0.05, 0.2, 0.1], conf: 0.9, text: 'Bassoon' },
          { cls: 'verbal_directive_comment', bbox: [0.3, 0.45, 0.7, 0.55], conf: 0.85 },
        ],
      },
      // Page 1: Bassoon music page (inherits part_label from pendingCoverRef Page 0!)
      {
        staff_count: 2,
        sp_px: 12,
        sys1_y0: 0.1,
        tokens: ['clef-F-4', 'bar', 'time-4-4'],
        measure_count: 4,
      },
      // Page 2: Scanned tacet for Bassoon (same as activeDoc AND same as next Page 3 -> activeDoc branch makes it internal tacet!)
      {
        staff_count: 0,
        prose_boxes: [
          { cls: 'part_label', bbox: [0.05, 0.05, 0.2, 0.1], conf: 0.9, text: 'Bassoon' },
          { cls: 'verbal_directive_comment', bbox: [0.3, 0.45, 0.7, 0.55], conf: 0.85 },
        ],
      },
      // Page 3: Bassoon continuation (has_opening_bar1_time=false, no title -> stays in doc 0)
      {
        staff_count: 2,
        sp_px: 12,
        sys1_y0: 0.1,
        part_label_text: 'Bassoon',
        tokens: [],
        measure_count: 4,
      },
      // Page 4: Scanned tacet for Timpani with verbal_directive_comment outside [0.25, 0.75] -> NOT scanned tacet, becomes cover
      {
        staff_count: 0,
        prose_boxes: [
          { cls: 'part_label', bbox: [0.05, 0.05, 0.2, 0.1], conf: 0.9, text: 'Timpani' },
          { cls: 'verbal_directive_comment', bbox: [0.3, 0.05, 0.7, 0.1], conf: 0.85 },
        ],
      },
      // Page 5: Timpani music
      {
        staff_count: 1,
        sp_px: 12,
        sys1_y0: 0.2,
        has_opening_bar1_time: true,
        measure_count: 5,
      },
      // Page 6: Scanned tacet for Tuba at EOF (nextNonBlank is null -> tacet_part!)
      {
        staff_count: 0,
        prose_boxes: [
          { cls: 'part_label', bbox: [0.05, 0.05, 0.2, 0.1], conf: 0.9, text: 'Tuba' },
          { cls: 'verbal_directive_comment', bbox: [0.3, 0.45, 0.7, 0.55], conf: 0.85 },
        ],
      },
      // Page 7: Blank trailing page after standalone tacet_part (activeDoc is null -> attaches to documents.at(-1).back_matter_pages)
      { staff_count: 0 },
    ];

    const res = await splitAndStitchPacketPages(pages);
    expect(res.documents).toHaveLength(3);
    expect(res.documents[0].cover_pages).toEqual([0]);
    expect(res.documents[0].part_label).toBe('Bassoon');
    expect(res.documents[0].interior_prose_pages).toEqual([2]);
    expect(res.documents[0].page_range).toEqual([1, 3]);

    expect(res.documents[1].cover_pages).toEqual([4]);
    expect(res.documents[1].part_label).toBe('Timpani');
    expect(res.documents[1].split_reason).toBe('new_part');

    expect(res.documents[2].split_reason).toBe('tacet_part');
    expect(res.documents[2].part_label).toBe('Tuba');
    expect(res.documents[2].back_matter_pages).toEqual([7]);
  });

  it('respects openBarLocked, openTieLocked, openTieOverride, running headers, and work group resolution without lastWorkRef', async () => {
    const pages = [
      // Page 0: Music with has_partial_bar=true (openBarLocked!)
      {
        staff_count: 2,
        sp_px: 12,
        sys1_y0: 0.2,
        part_label_text: 'Oboe 1',
        has_partial_bar: true,
        outgoing_prev_state: { clef: 'clef-G-2' },
      },
      // Page 1: Even with new title & new part, openBarLocked prevents split; passes outgoing_prev_state
      // Also sets has_open_tie=true for next page
      {
        staff_count: 2,
        sp_px: 12,
        sys1_y0: 0.2,
        prose_boxes: [{ cls: 'title', bbox: [0.2, 0.04, 0.8, 0.12], conf: 0.9 }],
        part_label_text: 'Oboe 2',
        has_opening_bar1_time: true,
        has_open_tie: true,
        last_bar: 'bar',
      },
      // Page 2: openTieLocked (last_bar !== 'bar-light-heavy') prevents split! Sets last_bar='bar-light-heavy' + has_open_tie=true
      {
        staff_count: 2,
        sp_px: 12,
        sys1_y0: 0.2,
        prose_boxes: [{ cls: 'title', bbox: [0.2, 0.04, 0.8, 0.12], conf: 0.9 }],
        part_label_text: 'Clarinet 1',
        has_opening_bar1_time: true,
        has_open_tie: true,
        last_bar: 'bar-light-heavy',
      },
      // Page 3: openTieOverride triggers! (qPrev.last_bar === 'bar-light-heavy' && hasP1Title && hasChangedPl)
      // Also tests resolveWorkGroupAndReason with lastWorkRef === null and hasChangedPart === true -> new_part
      {
        staff_count: 2,
        sp_px: 12,
        sys1_y0: 0.2,
        prose_boxes: [{ cls: 'title', bbox: [0.2, 0.04, 0.8, 0.12], conf: 0.9 }],
        part_label_text: 'Bassoon 1',
        has_opening_bar1_time: true,
        has_trailing_dc_ds_nav: true,
      },
      // Page 4: Running header on page_number_val=2 with small box + sys1_y0 < 0.14 -> NOT Page 1 title
      // Title box below sys1_y0 test covered below; here pnum >= 2 ignores small header
      {
        staff_count: 2,
        sp_px: 12,
        page_height_px: 1000,
        page_number_val: 2,
        sys1_y0: 0.1,
        prose_boxes: [{ cls: 'title', bbox: [0.3, 0.02, 0.7, 0.03], conf: 0.9 }],
        part_label_text: 'Bassoon 1',
        has_opening_bar1_time: true,
        last_bar: 'bar-light-heavy',
      },
      // Page 5: Same part label? No, NO part label and NO title_ref, barTerminal from qPrev -> wait:
      // To hit resolveWorkGroupAndReason with lastWorkRef === null and hasChangedPart === false -> new_work:
      // Make Page 5 have a Page-1 title (no title_feature, no part_label) with barTerminal=true!
      {
        staff_count: 2,
        sp_px: 12,
        sys1_y0: 0.2,
        prose_boxes: [{ cls: 'title', bbox: [0.2, 0.04, 0.8, 0.12], conf: 0.9 }],
        has_opening_bar1_time: true,
      },
      // Page 6: Title below sys1_y0 (by0 > sys1_y0 + 0.02) -> isPage1Title returns false, stays in same doc
      {
        staff_count: 2,
        sp_px: 12,
        sys1_y0: 0.1,
        prose_boxes: [{ cls: 'title', bbox: [0.2, 0.2, 0.8, 0.3], conf: 0.9 }],
        has_opening_bar1_time: true,
      },
      // Page 7: Trailing prose page at EOF when activeDoc is non-null -> back_matter_pages
      {
        staff_count: 0,
        pdf_text_lines: ['Back cover'],
      },
    ];

    const decoderSpy = vi.fn(async (page, _idx, _enc, prevState) => ({
      ...page,
      seenPrevState: prevState,
    }));
    const encoderSpy = vi.fn(async (page) => ({ ...page }));

    const res = await splitAndStitchPacketPages(pages, encoderSpy, decoderSpy);
    expect(encoderSpy).toHaveBeenCalledTimes(pages.length);
    // Page 1 had openBarLocked, so initPrevState was passed directly without speculative suppression
    expect(decoderSpy).toHaveBeenCalledWith(pages[1], 1, expect.anything(), { clef: 'clef-G-2' });

    expect(res.documents).toHaveLength(3);
    expect(res.documents[0].page_range).toEqual([0, 2]);
    expect(res.documents[1].page_range).toEqual([3, 4]);
    expect(res.documents[1].split_reason).toBe('new_part');
    expect(res.documents[2].page_range).toEqual([5, 6]);
    expect(res.documents[2].split_reason).toBe('new_work');
    expect(res.documents[2].work_group_id).toBe(1);
    expect(res.documents[2].back_matter_pages).toEqual([7]);
  });

  it('re-runs decoder once with qPrevState when speculative split is declined and handles pendingCoverRef fallback', async () => {
    const f1 = makeFeature(400);
    const f2 = makePerturbedFeature(f1, 0.05, 401);
    const pages = [
      // Page 0: Music page 0 with title_feature
      {
        staff_count: 2,
        sp_px: 12,
        sys1_y0: 0.2,
        prose_boxes: [{ cls: 'title', bbox: [0.2, 0.04, 0.8, 0.12], conf: 0.9 }],
        title_feature: f1,
        part_label_text: 'Flute',
        has_opening_bar1_time: true,
        last_bar: 'bar',
        outgoing_prev_state: { key: 'key+1' },
      },
      // Page 1: Speculative trigger (hasP1Title=true, same part, no bar1 time, not barTerminal) -> declines split -> re-runs decoder!
      {
        staff_count: 2,
        sp_px: 12,
        sys1_y0: 0.2,
        prose_boxes: [{ cls: 'title', bbox: [0.2, 0.04, 0.8, 0.12], conf: 0.9 }],
        title_feature: f1,
        part_label_text: 'Flute',
        has_opening_bar1_time: false,
        last_bar: 'bar-light-heavy',
      },
      // Page 2: Cover page with title_feature and part_label
      {
        staff_count: 0,
        prose_boxes: [{ cls: 'title', bbox: [0.2, 0.2, 0.8, 0.3], conf: 0.9 }],
        title_feature: f2,
        part_label_text: 'Oboe',
      },
      // Page 3: Music page after cover (no title on this page, no part_label -> inherits from pendingCoverRef Page 2)
      {
        staff_count: 2,
        sp_px: 12,
        sys1_y0: 0.1,
        has_opening_bar1_time: true,
        last_bar: 'bar-light-heavy',
      },
      // Page 4: Music page with hasP1Title=false, small title & sys1_y0=0.1, but changed part + barTerminal -> ruleB split!
      {
        staff_count: 2,
        sp_px: 12,
        sys1_y0: 0.1,
        prose_boxes: [{ cls: 'title', bbox: [0.2, 0.02, 0.8, 0.03], conf: 0.9 }],
        part_label_text: 'Clarinet',
        has_opening_bar1_time: false,
      },
    ];

    const p1PrevStates: Array<unknown> = [];
    const decoderFn = vi.fn(async (page, idx, _enc, prevState) => {
      if (idx === 1) p1PrevStates.push(prevState);
      return { ...page };
    });

    const res = await splitAndStitchPacketPages(pages, null, decoderFn);
    expect(p1PrevStates).toEqual([null, { key: 'key+1' }]);
    expect(res.documents).toHaveLength(3);
    expect(res.documents[1].cover_pages).toEqual([2]);
    expect(res.documents[1].part_label).toBe('Oboe');
    expect(res.documents[1].split_reason).toBe('new_part');
    expect(res.documents[2].part_label).toBe('Clarinet');
    expect(res.documents[2].split_reason).toBe('new_part');
  });

  it('triggers refForWork fallback to pendingCoverRef when music page has small non-feature title and splits on changed work', async () => {
    const fWork1 = makeOrthogonalFeature(16, 0);
    const fWork2 = makeOrthogonalFeature(16, 1);
    const pages = [
      {
        staff_count: 2,
        sp_px: 12,
        sys1_y0: 0.2,
        prose_boxes: [{ cls: 'title', bbox: [0.2, 0.04, 0.8, 0.12], conf: 0.9 }],
        title_feature: fWork1,
        part_label_text: 'Flute',
        has_opening_bar1_time: true,
      },
      {
        staff_count: 0,
        prose_boxes: [{ cls: 'title', bbox: [0.2, 0.2, 0.8, 0.3], conf: 0.9 }],
        title_feature: fWork2,
      },
      {
        staff_count: 2,
        sp_px: 12,
        sys1_y0: 0.2,
        prose_boxes: [{ cls: 'title', bbox: [0.2, 0.04, 0.8, 0.12], conf: 0.9 }],
        // hasP1Title is true, so refForWork starts as enc, which has title box -> sim is null if no title_feature;
        // omit title_box & title_feature on music page? If hasP1Title is false, refForWork becomes pendingCoverRef directly.
        // Wait: if hasP1Title is true because of a title box, getBestBox(refForWork, 'title') is truthy.
        // Let's test when cover has title_feature and music page has NO title box!
        has_opening_bar1_time: true,
      },
    ];
    const res = await splitAndStitchPacketPages(pages);
    expect(res.documents).toHaveLength(2);
    expect(res.documents[1].split_reason).toBe('new_work');
    expect(res.documents[1].work_group_id).toBe(1);
  });

  it('handles cover-triggered music page without title_feature and non-cover non-music flush before music split', async () => {
    const fWork1 = makeOrthogonalFeature(16, 0);
    const pages = [
      {
        staff_count: 2,
        sp_px: 12,
        sys1_y0: 0.2,
        title_feature: fWork1,
        prose_boxes: [{ cls: 'title', bbox: [0.2, 0.04, 0.8, 0.12], conf: 0.9 }],
        part_label_text: 'Violin',
        has_opening_bar1_time: true,
        last_bar: 'bar-light-heavy',
      },
      // Non-music page with NO cover signal (blank, missing staff_count)
      {},
      // Music page 2 with changed part & barTerminal -> splits, Page 1 becomes cover_pages of new doc!
      {
        staff_count: 2,
        sp_px: 12,
        sys1_y0: 0.1,
        part_label_text: 'Viola',
        has_opening_bar1_time: true,
      },
      // Non-cover prose page directly followed by same-doc music page -> flushes to interior_prose_pages!
      {
        staff_count: 0,
        prose_boxes: [{ cls: 'copyright_footer', bbox: [0.1, 0.85, 0.9, 0.95], conf: 0.8 }],
      },
      {
        staff_count: 2,
        sp_px: 12,
        sys1_y0: 0.1,
        has_opening_bar1_time: false,
      },
    ];
    const res = await splitAndStitchPacketPages(pages);
    expect(res.documents).toHaveLength(2);
    expect(res.documents[1].cover_pages).toEqual([1]);
    expect(res.documents[1].interior_prose_pages).toEqual([3]);
    expect(res.documents[1].split_reason).toBe('new_part');
  });

  it('assigns pending non-music cover pages to standalone tacet_part when activeDoc is null and handles scanned tacet with null _part_ref', async () => {
    const pages = [
      // Page 0: Cover before standalone tacet (activeDoc is null -> coverForTacet)
      {
        staff_count: 0,
        prose_boxes: [{ cls: 'title', bbox: [0.2, 0.2, 0.8, 0.3], conf: 0.9 }],
      },
      // Page 1: Standalone digital tacet
      {
        staff_count: 0,
        pdf_text_lines: ['TACET'],
        part_label_text: 'Harp',
      },
      // Page 2: Music page without explicit part_label -> activeDoc._part_ref is null
      {
        staff_count: 2,
        sp_px: 12,
        sys1_y0: 0.1,
      },
      // Page 3: Scanned tacet candidate while activeDoc._part_ref is null -> hits activeDoc._part_ref ?? {}
      {
        staff_count: 0,
        prose_boxes: [
          { cls: 'part_label', bbox: [0.05, 0.05, 0.2, 0.1], conf: 0.9, text: 'Percussion' },
          { cls: 'verbal_directive_comment', bbox: [0.3, 0.45, 0.7, 0.55], conf: 0.85 },
        ],
      },
      // Page 4: Music page for Timpani (different part -> scanned tacet on Page 3 was tacet_part)
      {
        staff_count: 2,
        sp_px: 12,
        sys1_y0: 0.1,
        part_label_text: 'Timpani',
      },
    ];
    const res = await splitAndStitchPacketPages(pages);
    expect(res.documents).toHaveLength(4);
    expect(res.documents[0].split_reason).toBe('tacet_part');
    expect(res.documents[0].cover_pages).toEqual([0]);
    expect(res.documents[2].split_reason).toBe('tacet_part');
    expect(res.documents[2].part_label).toBe('Percussion');
  });
});

describe('computeSplitF1', () => {
  it('computes exact F1 across empty, identical, partial, duplicate, and disjoint boundary sets', () => {
    expect(computeSplitF1([], [])).toBe(1.0);
    expect(computeSplitF1([], [1, 2])).toBe(0);
    expect(computeSplitF1([1, 2], [])).toBe(0);
    expect(computeSplitF1([1, 3, 3], [1, 3])).toBe(1.0);
    expect(computeSplitF1([1, 2], [3, 4])).toBe(0);
    // pred={1,2}, gt={1,3,4} -> tp=1, prec=0.5, rec=1/3 -> F1 = 2*(1/6)/(5/6) = 0.4
    expect(computeSplitF1([1, 2], [1, 3, 4])).toBeCloseTo(0.4, 6);
  });
});
