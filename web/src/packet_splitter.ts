/**
 * Resilient OCR-free multi-part packet & anthology splitter (`splitAndStitchPacketPages`).
 * Exact parity with `tmp-train/mvd/packet_splitter.py` (Spec §5.3.2 & §5.3.3, Review Focus #2).
 */

export type NormBbox = readonly [number, number, number, number] | readonly number[];

export interface ProseBox {
  cls: string;
  bbox: NormBbox;
  conf?: number;
  orientation_deg?: number;
  text?: string;
  [key: string]: unknown;
}

export interface P3FeatureMap {
  data: ArrayLike<number>;
  channels: number;
  height: number;
  width: number;
}

export interface OcrRegionInput {
  page_index?: number;
  [key: string]: unknown;
}

export interface OcrRegionOutput extends OcrRegionInput {
  page_index: number;
}

export interface FlaggedMeasureInput {
  system_index?: number;
  part_id?: string;
  measure?: number;
  actual_beats?: number | null;
  expected_beats?: number | null;
  confidence?: number;
  flags?: readonly string[];
  norm_bbox?: NormBbox | null;
}

export interface FlaggedMeasure {
  page_index: number;
  system_index: number;
  part_id: string;
  measure: number;
  actual_beats: number | null;
  expected_beats: number | null;
  confidence: number;
  flags: string[];
  norm_bbox: NormBbox | null;
}

export interface PacketPageLike {
  staff_count?: number;
  sp_px?: number;
  page_height_px?: number;
  sys1_y0?: number | null;
  page_number_val?: number | null;
  prose_boxes?: readonly ProseBox[];
  pdf_text_lines?: readonly string[];
  p3?: P3FeatureMap | null;
  title_bbox?: NormBbox | null;
  title_feature?: ArrayLike<number> | null;
  part_label_text?: string | null;
  part_name?: string | null;
  part_label_feature?: ArrayLike<number> | null;
  has_opening_bar1_time?: boolean;
  tokens?: readonly string[];
  has_partial_bar?: boolean;
  last_bar?: string | null;
  has_open_tie?: boolean;
  has_trailing_dc_ds_nav?: boolean;
  outgoing_prev_state?: unknown;
  ocr_regions?: readonly OcrRegionInput[];
  flagged_measures?: readonly FlaggedMeasureInput[];
  mscz_warnings?: readonly FlaggedMeasureInput[];
  measure_count?: number;
  [key: string]: unknown;
}

export interface PacketDocument {
  document_index: number;
  work_group_id: number;
  split_reason: string;
  page_range: [number, number];
  cover_pages: number[];
  interior_prose_pages: number[];
  back_matter_pages: number[];
  is_music_score: boolean;
  part_label: string | null;
  mscz_bytes: Uint8Array | null;
  musicxml: string;
  metadata: Record<string, unknown>;
  ocr_regions: OcrRegionOutput[];
  flagged_measures: FlaggedMeasure[];
}

export interface SplitAndStitchResult {
  documents: PacketDocument[];
}

export type PacketEncoderFn<TPage = PacketPageLike> = (
  page: TPage,
  pageIndex: number,
) => Promise<PacketPageLike> | PacketPageLike;

export type PacketDecoderFn<TPage = PacketPageLike> = (
  page: TPage,
  pageIndex: number,
  encodedPage: PacketPageLike,
  prevState: unknown,
) => Promise<PacketPageLike> | PacketPageLike;

interface InternalPacketDocument extends PacketDocument {
  _last_music_page: PacketPageLike | null;
  _title_ref: PacketPageLike | null;
  _part_ref: PacketPageLike | null;
  _measure_offset: number;
}

interface MakeDocParams {
  docIdx: number;
  workGroupId: number;
  splitReason: string;
  startPage: number;
  isMusicScore: boolean;
  partLabel?: string | null;
  coverPages?: readonly number[];
  titleRef?: PacketPageLike | null;
}

const TACET_LINE_RE = /^\s*(?:[\w\s.\-()]{0,24}\b)?tacet\b(?:\s+[\w\s.\-]{0,24})?\s*$/i;
const TRAILING_NUM_RE = /(?:\b(\d+|[ivxlcdm]+)\s*)$/i;

function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = Math.min(a.length, b.length);
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 1e-8 ? dot / denom : 0;
}

function levenshtein(s1: string, s2: string): number {
  if (s1 === s2) return 0;
  if (!s1.length) return s2.length;
  if (!s2.length) return s1.length;
  let prev = Array.from({ length: s2.length + 1 }, (_, i) => i);
  for (let i = 1; i <= s1.length; i++) {
    const curr = [i];
    for (let j = 1; j <= s2.length; j++) {
      const cost = s1[i - 1] === s2[j - 1] ? 0 : 1;
      curr.push(Math.min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost));
    }
    prev = curr;
  }
  return prev[s2.length];
}

function getBestBox(
  page: PacketPageLike | null | undefined,
  clsName: string,
  minConf = 0,
): ProseBox | null {
  let best: ProseBox | null = null;
  for (const b of page?.prose_boxes ?? []) {
    if (b.cls === clsName && Number(b.conf ?? 0) >= minConf) {
      if (!best || Number(b.conf ?? 0) > Number(best.conf ?? 0)) best = b;
    }
  }
  return best;
}

function extractP3RoiVec(
  p3Obj: P3FeatureMap,
  bbox: NormBbox,
  dy = 0,
  dx = 0,
  trailing2x = false,
): Float32Array {
  const { data, channels: c, height: h3, width: w3 } = p3Obj;
  const gx0 = Math.max(0, Math.min(w3 - 1, Math.round(bbox[0] * w3) + dx));
  const gy0 = Math.max(0, Math.min(h3 - 1, Math.round(bbox[1] * h3) + dy));
  const gx1 = Math.max(gx0 + 1, Math.min(w3, Math.round(bbox[2] * w3) + dx));
  const gy1 = Math.max(gy0 + 1, Math.min(h3, Math.round(bbox[3] * h3) + dy));
  const rh = gy1 - gy0;
  const rw = gx1 - gx0;
  const out = new Float32Array(c * 4 * 16);
  let normSq = 0;

  for (let ch = 0; ch < c; ch++) {
    const chOff = ch * h3 * w3;
    for (let oy = 0; oy < 4; oy++) {
      const y0 = gy0 + Math.floor((oy * rh) / 4);
      const y1 = Math.min(gy1, Math.max(y0 + 1, gy0 + Math.ceil(((oy + 1) * rh) / 4)));
      for (let ox = 0; ox < 16; ox++) {
        const x0 = gx0 + Math.floor((ox * rw) / 16);
        const x1 = Math.min(gx1, Math.max(x0 + 1, gx0 + Math.ceil(((ox + 1) * rw) / 16)));
        let sum = 0;
        let cnt = 0;
        for (let y = y0; y < y1; y++) {
          const rowOff = chOff + y * w3;
          for (let x = x0; x < x1; x++) {
            sum += data[rowOff + x];
            cnt += 1;
          }
        }
        let val = cnt > 0 ? sum / cnt : 0;
        if (trailing2x && ox >= 12) val *= 2.0;
        const idx = (ch * 4 + oy) * 16 + ox;
        out[idx] = val;
        normSq += val * val;
      }
    }
  }
  const norm = Math.sqrt(normSq);
  if (norm > 1e-8) {
    for (let i = 0; i < out.length; i++) out[i] /= norm;
  }
  return out;
}

export function computeTitleRoiSimilarity(
  pageA: PacketPageLike | null | undefined,
  pageB: PacketPageLike | null | undefined,
): number | null {
  const sims: number[] = [];
  const bboxA = pageA?.title_bbox ?? getBestBox(pageA, 'title')?.bbox ?? null;
  const bboxB = pageB?.title_bbox ?? getBestBox(pageB, 'title')?.bbox ?? null;

  if (pageA?.p3 && pageB?.p3 && bboxA && bboxB) {
    const va = extractP3RoiVec(pageA.p3, bboxA, 0, 0, false);
    let best = -1;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const vb = extractP3RoiVec(pageB.p3, bboxB, dy, dx, false);
        const c = cosine(va, vb);
        if (c > best) best = c;
      }
    }
    sims.push(best);
  }

  if (!sims.length && pageA?.title_feature && pageB?.title_feature) {
    sims.push(cosine(pageA.title_feature, pageB.title_feature));
  }

  return sims.length ? sims.reduce((a, b) => a + b, 0) / sims.length : null;
}

function getPartLabelText(page: PacketPageLike | null | undefined, minConf = 0.7): string | null {
  if (page?.part_label_text) return String(page.part_label_text).trim();
  if (page?.part_name) return String(page.part_name).trim();
  const box = getBestBox(page, 'part_label', minConf);
  if (box?.text) return String(box.text).trim();
  return null;
}

function hasExplicitPartLabel(page: PacketPageLike | null | undefined, minConf = 0.7): boolean {
  if (getBestBox(page, 'part_label', minConf)) return true;
  return Boolean(page?.part_label_text || page?.part_name);
}

export function arePartLabelsSame(
  pageA: PacketPageLike | null | undefined,
  pageB: PacketPageLike | null | undefined,
): boolean | null {
  const ta = getPartLabelText(pageA);
  const tb = getPartLabelText(pageB);
  if (ta !== null && tb !== null) {
    const na = ta.toLowerCase().replace(/\s+/g, ' ').trim();
    const nb = tb.toLowerCase().replace(/\s+/g, ' ').trim();
    if (na === nb) return true;
    const ma = TRAILING_NUM_RE.exec(na);
    const mb = TRAILING_NUM_RE.exec(nb);
    if (ma && mb && ma[1] !== mb[1]) return false;
    const dist = levenshtein(na, nb);
    return dist / Math.max(na.length, nb.length, 1) <= 0.2;
  }

  const ba = getBestBox(pageA, 'part_label', 0.7)?.bbox ?? null;
  const bb = getBestBox(pageB, 'part_label', 0.7)?.bbox ?? null;
  if (pageA?.p3 && pageB?.p3 && ba && bb) {
    const va = extractP3RoiVec(pageA.p3, ba, 0, 0, true);
    const vb = extractP3RoiVec(pageB.p3, bb, 0, 0, true);
    return cosine(va, vb) >= 0.8;
  }
  if (pageA?.part_label_feature && pageB?.part_label_feature) {
    return cosine(pageA.part_label_feature, pageB.part_label_feature) >= 0.8;
  }
  return null;
}

function isPage1Title(page: PacketPageLike, isMusicPage = true): boolean {
  const tbox = getBestBox(page, 'title', 0.65);
  if (!tbox) return false;
  const [, by0, , by1] = tbox.bbox;
  const bhNorm = Math.max(0, by1 - by0);
  const pageHPx = Number(page.page_height_px ?? 1000.0);
  const spPx = Number(page.sp_px ?? 12.0);
  const bhPx = bhNorm * pageHPx;
  const sys1Y0 = page.sys1_y0 ?? null;

  const pnum = page.page_number_val ?? null;
  if (pnum !== null && Number(pnum) >= 2 && bhPx < 1.6 * spPx && (sys1Y0 === null || Number(sys1Y0) < 0.14)) {
    return false;
  }
  if (isMusicPage) {
    if (sys1Y0 !== null && by0 > Number(sys1Y0) + 0.02) return false;
    return bhPx >= 1.6 * spPx || (sys1Y0 !== null && Number(sys1Y0) >= 0.14);
  }
  return 0.5 * (by0 + by1) < 0.65;
}

function isDigitalTacet(page: PacketPageLike | null | undefined): boolean {
  const lines = page?.pdf_text_lines;
  if (!Array.isArray(lines) || !lines.length) return false;
  for (const raw of lines) {
    const s = String(raw).trim();
    if (!s) continue;
    const words = s.split(/\s+/);
    if (s.includes('. ') && words.length > 6) continue;
    if (words.length <= 6 && TACET_LINE_RE.test(s)) return true;
  }
  return false;
}

function isScannedTacetCandidate(page: PacketPageLike | null | undefined): boolean {
  if (Array.isArray(page?.pdf_text_lines) && page.pdf_text_lines.length > 0) return false;
  const pl = getBestBox(page, 'part_label', 0.7);
  const vd = getBestBox(page, 'verbal_directive_comment', 0.65);
  if (!pl || !vd) return false;
  const yc = 0.5 * (vd.bbox[1] + vd.bbox[3]);
  return yc >= 0.25 && yc <= 0.75;
}

function isBlankPage(page: PacketPageLike | null | undefined): boolean {
  return Number(page?.staff_count ?? 0) === 0 && !(page?.prose_boxes?.length || page?.pdf_text_lines?.length);
}

function hasOpeningBar1Time(dec: PacketPageLike | null | undefined): boolean {
  if (dec?.has_opening_bar1_time !== undefined) return Boolean(dec.has_opening_bar1_time);
  for (const tok of dec?.tokens ?? []) {
    if (tok.startsWith('bar') && tok !== 'bar-rest') return false;
    if (tok.startsWith('time-')) return true;
  }
  return false;
}

function makeDoc({
  docIdx,
  workGroupId,
  splitReason,
  startPage,
  isMusicScore,
  partLabel = null,
  coverPages = [],
  titleRef = null,
}: MakeDocParams): InternalPacketDocument {
  return {
    document_index: docIdx,
    work_group_id: workGroupId,
    split_reason: splitReason,
    page_range: [startPage, startPage],
    cover_pages: [...coverPages],
    interior_prose_pages: [],
    back_matter_pages: [],
    is_music_score: isMusicScore,
    part_label: partLabel,
    mscz_bytes: null,
    musicxml: '',
    metadata: {},
    ocr_regions: [],
    flagged_measures: [],
    _last_music_page: null,
    _title_ref: titleRef,
    _part_ref: null,
    _measure_offset: 0,
  };
}

function appendPageArtifacts(
  doc: InternalPacketDocument,
  pageIdx: number,
  dec: PacketPageLike | null | undefined,
): void {
  for (const r of dec?.ocr_regions ?? []) {
    doc.ocr_regions.push({ ...r, page_index: pageIdx });
  }
  const mOff = doc._measure_offset;
  for (const fm of dec?.flagged_measures ?? []) {
    doc.flagged_measures.push({
      page_index: pageIdx,
      system_index: Number(fm.system_index ?? 0),
      part_id: String(fm.part_id ?? 'P1'),
      measure: mOff + Number(fm.measure ?? 0),
      actual_beats: fm.actual_beats ?? null,
      expected_beats: fm.expected_beats ?? null,
      confidence: Number(fm.confidence ?? 0),
      flags: [...(fm.flags ?? [])],
      norm_bbox: fm.norm_bbox ?? null,
    });
  }
  for (const w of dec?.mscz_warnings ?? []) {
    doc.flagged_measures.push({
      page_index: pageIdx,
      system_index: Number(w.system_index ?? 0),
      part_id: String(w.part_id ?? 'P1'),
      measure: mOff + Number(w.measure ?? 0),
      actual_beats: w.actual_beats ?? null,
      expected_beats: w.expected_beats ?? null,
      confidence: Number(w.confidence ?? 1),
      flags: [...(w.flags ?? ['printed_meter_mismatch'])],
      norm_bbox: w.norm_bbox ?? null,
    });
  }
  doc._measure_offset = mOff + Number(dec?.measure_count ?? 0);
}

export async function splitAndStitchPacketPages<TPage extends PacketPageLike = PacketPageLike>(
  pages: readonly TPage[],
  encoderFn: PacketEncoderFn<TPage> | null = null,
  decoderFn: PacketDecoderFn<TPage> | null = null,
): Promise<SplitAndStitchResult> {
  const nPages = pages.length;
  if (nPages === 0) return { documents: [] };

  // Stage 1: Encoder pass cached once per page
  const encoded: PacketPageLike[] = [];
  for (let i = 0; i < nPages; i++) {
    encoded.push(encoderFn ? await encoderFn(pages[i], i) : { ...pages[i] });
  }

  const documents: InternalPacketDocument[] = [];
  let activeDoc: InternalPacketDocument | null = null;
  let lastWorkRef: PacketPageLike | null = null;
  let lastWorkGroupId = 0;
  let pendingNonMusicPages: number[] = [];
  let pendingCoverSignal = false;
  let pendingCoverRef: PacketPageLike | null = null;

  const nextNonBlank = (startIdx: number): PacketPageLike | null => {
    for (let k = startIdx; k < nPages; k++) {
      if (!isBlankPage(encoded[k])) return encoded[k];
    }
    return null;
  };

  const resolveWorkGroupAndReason = (
    curRef: PacketPageLike,
    hasChangedPart: boolean,
  ): [number, string] => {
    if (documents.length === 0) return [0, 'first_document'];
    if (lastWorkRef) {
      const sim = computeTitleRoiSimilarity(curRef, lastWorkRef);
      if (sim !== null) {
        if (sim >= 0.7) return [lastWorkGroupId, 'new_part'];
        lastWorkGroupId += 1;
        return [lastWorkGroupId, 'new_work'];
      }
    }
    if (hasChangedPart) return [lastWorkGroupId, 'new_part'];
    lastWorkGroupId += 1;
    return [lastWorkGroupId, 'new_work'];
  };

  for (let pIdx = 0; pIdx < nPages; pIdx++) {
    const enc = encoded[pIdx];
    const isMusic = Number(enc.staff_count ?? 0) > 0;

    if (!isMusic) {
      const isDigital = isDigitalTacet(enc);
      const isScannedCand = isScannedTacetCandidate(enc);
      let isTacet = false;
      if (isDigital) {
        isTacet = true;
      } else if (isScannedCand) {
        const nxt = nextNonBlank(pIdx + 1);
        if (!nxt) {
          isTacet = true;
        } else {
          const sameNext = arePartLabelsSame(enc, nxt);
          if (sameNext === false || (activeDoc && arePartLabelsSame(enc, activeDoc._part_ref ?? {}) === true)) {
            isTacet = true;
          }
        }
      }

      if (isTacet) {
        const tacetPl = getPartLabelText(enc);
        let isInternal = false;
        if (activeDoc) {
          if (!hasExplicitPartLabel(enc)) {
            isInternal = true;
          } else if (activeDoc._part_ref && arePartLabelsSame(enc, activeDoc._part_ref) === true) {
            isInternal = true;
          }
        }

        if (isInternal && activeDoc) {
          if (pendingNonMusicPages.length) {
            activeDoc.interior_prose_pages.push(...pendingNonMusicPages);
            pendingNonMusicPages = [];
            pendingCoverSignal = false;
            pendingCoverRef = null;
          }
          activeDoc.interior_prose_pages.push(pIdx);
          activeDoc.page_range[1] = pIdx;
        } else {
          let coverForTacet: number[] = [];
          if (pendingNonMusicPages.length) {
            if (activeDoc) {
              activeDoc.interior_prose_pages.push(...pendingNonMusicPages);
              activeDoc.page_range[1] = Math.max(
                activeDoc.page_range[1],
                pendingNonMusicPages[pendingNonMusicPages.length - 1],
              );
            } else {
              coverForTacet = [...pendingNonMusicPages];
            }
            pendingNonMusicPages = [];
            pendingCoverSignal = false;
            pendingCoverRef = null;
          }

          let wgId = lastWorkGroupId;
          if (lastWorkRef) {
            const sim = computeTitleRoiSimilarity(enc, lastWorkRef);
            if (sim !== null && sim < 0.7) {
              lastWorkGroupId += 1;
              wgId = lastWorkGroupId;
            }
          }
          const tacetDoc = makeDoc({
            docIdx: documents.length,
            workGroupId: wgId,
            splitReason: 'tacet_part',
            startPage: pIdx,
            isMusicScore: false,
            partLabel: tacetPl,
            coverPages: coverForTacet,
            titleRef: enc.title_feature || getBestBox(enc, 'title') ? enc : null,
          });
          appendPageArtifacts(tacetDoc, pIdx, enc);
          documents.push(tacetDoc);
          activeDoc = null;
        }
        continue;
      }

      pendingNonMusicPages.push(pIdx);
      const hasCovTitle = isPage1Title(enc, false);
      const hasCovChangedPl =
        hasExplicitPartLabel(enc, 0.7) &&
        (!activeDoc || !activeDoc._part_ref || arePartLabelsSame(enc, activeDoc._part_ref) === false);
      if (hasCovTitle || hasCovChangedPl) {
        pendingCoverSignal = true;
        pendingCoverRef = enc;
      }
      continue;
    }

    // --- Music Page p ---
    const qPrev = activeDoc ? activeDoc._last_music_page : null;
    const hasP1Title = isPage1Title(enc, true);
    const hasExplicitPl = hasExplicitPartLabel(enc, 0.7);
    const plSame =
      activeDoc && activeDoc._part_ref && hasExplicitPl ? arePartLabelsSame(enc, activeDoc._part_ref) : null;
    const hasChangedPl = hasExplicitPl && plSame === false;

    const openBarLocked = Boolean(qPrev && qPrev.has_partial_bar);
    const openTieOverride = Boolean(
      qPrev && qPrev.last_bar === 'bar-light-heavy' && hasP1Title && hasChangedPl,
    );
    const openTieLocked = Boolean(qPrev && qPrev.has_open_tie) && !openTieOverride;
    const lockClear = !openBarLocked && !openTieLocked;

    const speculativeTrigger = hasP1Title || hasChangedPl;
    const suppressPrevState = lockClear && (!activeDoc || pendingCoverSignal || speculativeTrigger);
    const wasSpeculative = lockClear && Boolean(activeDoc) && !pendingCoverSignal && speculativeTrigger;

    const qPrevState = qPrev ? qPrev.outgoing_prev_state ?? null : null;
    const initPrevState = suppressPrevState ? null : qPrevState;
    let dec = decoderFn ? await decoderFn(pages[pIdx], pIdx, enc, initPrevState) : { ...enc };

    const barTerminal = Boolean(
      qPrev && (qPrev.last_bar === 'bar-light-heavy' || qPrev.has_trailing_dc_ds_nav),
    );
    const hasBar1Time = hasOpeningBar1Time(dec);
    const titleSimActive =
      activeDoc && activeDoc._title_ref ? computeTitleRoiSimilarity(enc, activeDoc._title_ref) : null;
    const mvtSamePartGuard = plSame === true && titleSimActive !== null && titleSimActive >= 0.7;

    const ruleA = hasP1Title && (hasBar1Time || barTerminal) && !mvtSamePartGuard;
    const ruleB = hasChangedPl && (hasBar1Time || barTerminal);
    const shouldSplit = lockClear && (!activeDoc || pendingCoverSignal || ruleA || ruleB);

    if (wasSpeculative && !shouldSplit && decoderFn) {
      dec = await decoderFn(pages[pIdx], pIdx, enc, qPrevState);
    }

    if (shouldSplit || !activeDoc) {
      const covPages = [...pendingNonMusicPages];
      let refForWork = pendingCoverRef && !hasP1Title ? pendingCoverRef : enc;
      if (!refForWork.title_feature && !getBestBox(refForWork, 'title') && pendingCoverRef) {
        refForWork = pendingCoverRef;
      }

      const [wgId, reason] = resolveWorkGroupAndReason(
        refForWork,
        hasChangedPl || Boolean(pendingCoverRef && hasExplicitPartLabel(pendingCoverRef, 0.7)),
      );
      const plText = getPartLabelText(enc) ?? (pendingCoverRef ? getPartLabelText(pendingCoverRef) : null);
      const partRef = hasExplicitPl
        ? enc
        : pendingCoverRef && hasExplicitPartLabel(pendingCoverRef, 0.7)
          ? pendingCoverRef
          : null;

      const newDoc = makeDoc({
        docIdx: documents.length,
        workGroupId: wgId,
        splitReason: reason,
        startPage: pIdx,
        isMusicScore: true,
        partLabel: plText,
        coverPages: covPages,
        titleRef: refForWork.title_feature || getBestBox(refForWork, 'title') ? refForWork : null,
      });
      newDoc._part_ref = partRef;
      newDoc._last_music_page = dec;
      appendPageArtifacts(newDoc, pIdx, dec);
      documents.push(newDoc);
      activeDoc = newDoc;
      if (newDoc._title_ref) lastWorkRef = newDoc._title_ref;
      pendingNonMusicPages = [];
      pendingCoverSignal = false;
      pendingCoverRef = null;
    } else {
      if (pendingNonMusicPages.length) {
        activeDoc.interior_prose_pages.push(...pendingNonMusicPages);
        pendingNonMusicPages = [];
        pendingCoverSignal = false;
        pendingCoverRef = null;
      }
      activeDoc.page_range[1] = pIdx;
      activeDoc._last_music_page = dec;
      appendPageArtifacts(activeDoc, pIdx, dec);
    }
  }

  // Branch (iv): EOF flush -> ALL trailing pending_non_music_pages go to (active_doc ?? documents.at(-1)).back_matter_pages
  if (pendingNonMusicPages.length) {
    const target = activeDoc ?? (documents.length ? documents[documents.length - 1] : null);
    if (target) {
      target.back_matter_pages.push(...pendingNonMusicPages);
    } else {
      const standalone = makeDoc({
        docIdx: 0,
        workGroupId: 0,
        splitReason: 'non_music_only',
        startPage: pendingNonMusicPages[0],
        isMusicScore: false,
      });
      standalone.page_range = [pendingNonMusicPages[0], pendingNonMusicPages[pendingNonMusicPages.length - 1]];
      standalone.back_matter_pages = [...pendingNonMusicPages];
      documents.push(standalone);
    }
  }

  const cleanDocs: PacketDocument[] = documents.map(
    ({ _last_music_page: _lmp, _title_ref: _tr, _part_ref: _pr, _measure_offset: _mo, ...clean }) => clean,
  );
  return { documents: cleanDocs };
}

export function computeSplitF1(
  predBoundaries: readonly (number | string)[],
  gtBoundaries: readonly (number | string)[],
): number {
  const pSet = new Set(predBoundaries.map(Number));
  const gSet = new Set(gtBoundaries.map(Number));
  if (pSet.size === 0 && gSet.size === 0) return 1.0;
  let tp = 0;
  for (const x of pSet) {
    if (gSet.has(x)) tp += 1;
  }
  const prec = pSet.size ? tp / pSet.size : 0;
  const rec = gSet.size ? tp / gSet.size : 0;
  return prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
}
