/**
 * 11-class `ocr_regions[]` emitter and staff-safe upright OCR crop helper (JS).
 * Exact parity with `tmp-train/mvd/ocr_regions.py` (Spec §5.3.1).
 */

const BOILERPLATE_CLASSES = new Set(['page_number']);

const L3_TAG_TO_CLS = {
  '<tempo>': 'tempo_prose',
  '<dir>': 'verbal_directive_comment',
  '<reh>': 'section_header',
  '<part_name>': 'part_label',
};

const L3_COMPAT_CLASSES = {
  tempo_prose: new Set(['tempo_prose', 'verbal_directive_comment']),
  verbal_directive_comment: new Set(['verbal_directive_comment', 'tempo_prose', 'section_header']),
  section_header: new Set(['section_header', 'verbal_directive_comment']),
  part_label: new Set(['part_label']),
  lyric_block: new Set(['lyric_block']),
};

function clamp01(v) {
  const n = Number(v);
  if (n <= 0) return 0;
  if (n >= 1) return 1;
  return n;
}

function boxArea(b) {
  return Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
}

function boxInter(a, b) {
  const ix0 = Math.max(a[0], b[0]);
  const iy0 = Math.max(a[1], b[1]);
  const ix1 = Math.min(a[2], b[2]);
  const iy1 = Math.min(a[3], b[3]);
  return Math.max(0, ix1 - ix0) * Math.max(0, iy1 - iy0);
}

function boxIou(a, b) {
  const inter = boxInter(a, b);
  if (inter <= 0) return 0;
  const union = boxArea(a) + boxArea(b) - inter;
  return union > 1e-12 ? inter / union : 0;
}

function boxContainment(a, b) {
  const inter = boxInter(a, b);
  if (inter <= 0) return 0;
  const minArea = Math.min(boxArea(a), boxArea(b));
  return minArea > 1e-12 ? inter / minArea : 0;
}

function xIou(a, b) {
  const ix0 = Math.max(a[0], b[0]);
  const ix1 = Math.min(a[2], b[2]);
  const inter = Math.max(0, ix1 - ix0);
  if (inter <= 0) return 0;
  const ux0 = Math.min(a[0], b[0]);
  const ux1 = Math.max(a[2], b[2]);
  return inter / Math.max(1e-12, ux1 - ux0);
}

function yGap(a, b) {
  if (a[3] < b[1]) return b[1] - a[3];
  if (b[3] < a[1]) return a[1] - b[3];
  return 0;
}

function flattenBandBoxes(bands) {
  const flat = [];
  if (!Array.isArray(bands)) return flat;
  for (let bandIdx = 0; bandIdx < bands.length; bandIdx++) {
    const item = bands[bandIdx];
    if (item && Array.isArray(item.boxes) && Array.isArray(item.y_range_norm)) {
      const by0 = Number(item.y_range_norm[0]);
      const by1 = Number(item.y_range_norm[1]);
      const spanY = by1 - by0;
      for (const raw of item.boxes) {
        const [bx0, ly0, bx1, ly1] = raw.bbox;
        const clsName = String(raw.cls);
        flat.push({
          cls: clsName,
          orientation_deg: Number(raw.orientation_deg ?? 0),
          bbox: [clamp01(bx0), clamp01(by0 + ly0 * spanY), clamp01(bx1), clamp01(by0 + ly1 * spanY)],
          conf: Number(raw.conf ?? 1.0),
          is_boilerplate: BOILERPLATE_CLASSES.has(clsName),
          _band_idx: bandIdx,
        });
      }
    } else if (item && Array.isArray(item.bbox)) {
      const clsName = String(item.cls);
      const entry = {
        cls: clsName,
        orientation_deg: Number(item.orientation_deg ?? 0),
        bbox: item.bbox.map(clamp01),
        conf: Number(item.conf ?? 1.0),
        is_boilerplate: BOILERPLATE_CLASSES.has(clsName),
        _band_idx: item._band_idx ?? null,
      };
      if (item.omr_draft !== undefined) entry.omr_draft = item.omr_draft;
      if (item.musical_anchor !== undefined) entry.musical_anchor = item.musical_anchor;
      flat.push(entry);
    }
  }
  return flat;
}

function seamUnionBoxes(boxes, seamXIou = 0.6, seamYGap = 0.02) {
  let merged = boxes.map((b) => ({ ...b, bbox: [...b.bbox] }));
  let changed = true;
  while (changed) {
    changed = false;
    const out = [];
    const used = new Array(merged.length).fill(false);
    for (let i = 0; i < merged.length; i++) {
      if (used[i]) continue;
      const cur = merged[i];
      used[i] = true;
      for (let j = i + 1; j < merged.length; j++) {
        if (used[j]) continue;
        const other = merged[j];
        if (cur.cls !== other.cls || cur.orientation_deg !== other.orientation_deg) continue;
        if (cur._band_idx !== null && other._band_idx !== null && cur._band_idx === other._band_idx) continue;
        if (xIou(cur.bbox, other.bbox) >= seamXIou && yGap(cur.bbox, other.bbox) <= seamYGap) {
          cur.bbox = [
            Math.min(cur.bbox[0], other.bbox[0]),
            Math.min(cur.bbox[1], other.bbox[1]),
            Math.max(cur.bbox[2], other.bbox[2]),
            Math.max(cur.bbox[3], other.bbox[3]),
          ];
          cur.conf = Math.max(cur.conf, other.conf);
          cur._band_idx = null;
          used[j] = true;
          changed = true;
        }
      }
      out.push(cur);
    }
    merged = out;
  }
  return merged;
}

function classAwareNms(boxes, nmsIou = 0.45) {
  const byGroup = new Map();
  for (const b of boxes) {
    const key = `${b.cls}:${b.orientation_deg}`;
    if (!byGroup.has(key)) byGroup.set(key, []);
    byGroup.get(key).push(b);
  }
  const kept = [];
  for (const group of byGroup.values()) {
    group.sort((a, b) => (b.conf - a.conf) || (a.bbox[1] - b.bbox[1]) || (a.bbox[0] - b.bbox[0]));
    const suppressed = new Array(group.length).fill(false);
    for (let i = 0; i < group.length; i++) {
      if (suppressed[i]) continue;
      kept.push(group[i]);
      for (let j = i + 1; j < group.length; j++) {
        if (!suppressed[j] && boxIou(group[i].bbox, group[j].bbox) >= nmsIou) {
          suppressed[j] = true;
        }
      }
    }
  }
  return kept;
}

function lookupStat(map, idx) {
  if (!map || idx === null || idx === undefined) return null;
  if (Object.prototype.hasOwnProperty.call(map, idx)) return map[idx];
  const s = String(idx);
  if (Object.prototype.hasOwnProperty.call(map, s)) return map[s];
  return null;
}

function extractLayer3Regions(tokens, caXyStats) {
  if (!Array.isArray(tokens) || tokens.length === 0) return [];
  const notesMap = caXyStats?.notes ?? {};
  const spansMap = caXyStats?.spans ?? {};
  const l3Regions = [];
  let sysIdx = 0;
  let measure = 1;
  let spanIdx = 0;
  let i = 0;

  while (i < tokens.length) {
    const tok = tokens[i];
    if (tok === '<sys>') {
      sysIdx += 1;
      i += 1;
      continue;
    }
    if (tok.startsWith('bar') && tok !== 'bar-rest') {
      measure += 1;
      i += 1;
      continue;
    }

    if (Object.prototype.hasOwnProperty.call(L3_TAG_TO_CLS, tok) || tok === '<sys_lyr>') {
      const openTok = tok;
      let j = i + 1;
      const body = [];
      while (j < tokens.length && tokens[j] !== '</text_span>') {
        body.push(tokens[j]);
        j += 1;
      }
      const spanStat = lookupStat(spansMap, spanIdx);
      spanIdx += 1;
      i = j < tokens.length ? j + 1 : tokens.length;

      if (openTok === '<sys_lyr>') {
        let verse = 1;
        let k = 0;
        if (body.length > 0 && /^v\d+$/.test(body[0])) {
          verse = Number(body[0].slice(1));
          k = 1;
        }
        const partitions = new Map();
        const prevEndedHyphen = new Map();

        while (k < body.length) {
          if (/^@\d+$/.test(body[k])) {
            const nidx = Number(body[k].slice(1));
            k += 1;
            const parts = [];
            while (k < body.length && !/^@\d+$/.test(body[k])) {
              parts.push(body[k]);
              k += 1;
            }
            const draft = parts.join(' ').trim();
            const nstat = lookupStat(notesMap, nidx) || {};
            const sSys = Number(nstat.system_index ?? sysIdx);
            const sStaff = Number(nstat.staff_index ?? 0);
            const pkey = `${sSys}:${sStaff}:${verse}`;

            const prevHyph = prevEndedHyphen.get(pkey) ?? false;
            const startsHyph = draft.startsWith('-');
            const endsHyph = draft.endsWith('-');
            let affix = 'single';
            if ((prevHyph || startsHyph) && endsHyph) affix = 'middle';
            else if (endsHyph) affix = 'begin';
            else if (prevHyph || startsHyph) affix = 'end';
            prevEndedHyphen.set(pkey, endsHyph);

            if (!partitions.has(pkey)) {
              partitions.set(pkey, { sSys, sStaff, verse, syls: [] });
            }
            partitions.get(pkey).syls.push({
              note_index: nidx,
              measure: Number(nstat.measure ?? Math.max(1, measure - 1)),
              beat_num: Number(nstat.beat_num ?? 0),
              beat_den: Number(nstat.beat_den ?? 1),
              x_norm: Number(nstat.E_x ?? 0.0),
              syllable_affix: affix,
              omr_draft: draft,
            });
          } else {
            k += 1;
          }
        }

        for (const { sSys, sStaff, verse: sVerse, syls } of partitions.values()) {
          let bbox;
          if (spanStat && Array.isArray(spanStat.norm_bbox)) {
            bbox = spanStat.norm_bbox.map(clamp01);
          } else {
            const xs = syls.map((s) => s.x_norm);
            bbox = [
              xs.length ? clamp01(Math.min(...xs) - 0.02) : 0,
              0,
              xs.length ? clamp01(Math.max(...xs) + 0.05) : 1,
              0.05,
            ];
          }
          l3Regions.push({
            cls: 'lyric_block',
            orientation_deg: 0,
            bbox,
            conf: Number(spanStat?.conf ?? 0.9),
            is_boilerplate: false,
            omr_draft: syls.map((s) => s.omr_draft).join(' '),
            musical_anchor: {
              system_index: sSys,
              staff_index: sStaff,
              verse: sVerse,
              syllables: syls,
            },
          });
        }
      } else {
        const clsName = L3_TAG_TO_CLS[openTok];
        let anchorNidx = null;
        const textParts = [];
        for (const bt of body) {
          if (/^@\d+$/.test(bt) && anchorNidx === null) {
            anchorNidx = Number(bt.slice(1));
          } else {
            textParts.push(bt);
          }
        }
        const draft = textParts.join(' ').trim();
        const nstat = anchorNidx !== null ? lookupStat(notesMap, anchorNidx) : null;
        let bbox;
        if (spanStat && Array.isArray(spanStat.norm_bbox)) {
          bbox = spanStat.norm_bbox.map(clamp01);
        } else if (nstat) {
          const ex = Number(nstat.E_x ?? 0.1);
          const ey = Number(nstat.E_y ?? 0.1);
          bbox = [clamp01(ex - 0.05), clamp01(ey - 0.03), clamp01(ex + 0.1), clamp01(ey + 0.02)];
        } else {
          bbox = [0, 0, 0.1, 0.05];
        }
        l3Regions.push({
          cls: clsName,
          orientation_deg: 0,
          bbox,
          conf: Number(spanStat?.conf ?? 0.9),
          is_boilerplate: false,
          omr_draft: draft,
          musical_anchor: {
            part_id: String(nstat?.part_id ?? 'P1'),
            measure: Number(nstat?.measure ?? Math.max(1, measure - 1)),
            beat_num: Number(nstat?.beat_num ?? 0),
            beat_den: Number(nstat?.beat_den ?? 1),
            tag: openTok,
          },
        });
      }
      continue;
    }
    i += 1;
  }
  return l3Regions;
}

function dedupAgainstLayer3(headBoxes, l3Regions, l3Iou = 0.35, l3Containment = 0.6) {
  const out = [];
  const matchedL3 = new Array(l3Regions.length).fill(false);

  for (const hb of headBoxes) {
    let bestJ = -1;
    let bestScore = 0;
    const compat = L3_COMPAT_CLASSES[hb.cls] ?? new Set([hb.cls]);
    for (let j = 0; j < l3Regions.length; j++) {
      if (matchedL3[j] || !compat.has(l3Regions[j].cls)) continue;
      const iou = boxIou(hb.bbox, l3Regions[j].bbox);
      const cont = boxContainment(hb.bbox, l3Regions[j].bbox);
      if (iou >= l3Iou || cont >= l3Containment) {
        const score = Math.max(iou, cont);
        if (score > bestScore) {
          bestScore = score;
          bestJ = j;
        }
      }
    }
    const clean = {
      cls: hb.cls,
      orientation_deg: hb.orientation_deg,
      bbox: hb.bbox,
      conf: hb.conf,
      is_boilerplate: hb.is_boilerplate,
    };
    if (hb.omr_draft !== undefined) clean.omr_draft = hb.omr_draft;
    if (hb.musical_anchor !== undefined) clean.musical_anchor = hb.musical_anchor;
    if (bestJ >= 0) {
      matchedL3[bestJ] = true;
      const l3 = l3Regions[bestJ];
      clean.musical_anchor = l3.musical_anchor;
      if (l3.omr_draft !== undefined) clean.omr_draft = l3.omr_draft;
      clean.conf = Math.max(clean.conf, l3.conf);
    }
    out.push(clean);
  }

  for (let j = 0; j < l3Regions.length; j++) {
    if (!matchedL3[j]) out.push(l3Regions[j]);
  }

  out.sort((a, b) => (a.bbox[1] - b.bbox[1]) || (a.bbox[0] - b.bbox[0]) || a.cls.localeCompare(b.cls));
  return out;
}

export function emitOcrRegions(bands, tokens = [], caXyStats = null, contentHwPx = null, opts = {}) {
  void contentHwPx;
  const seamXIou = opts.seamXIou ?? 0.6;
  const seamYGap = opts.seamYGap ?? 0.02;
  const nmsIou = opts.nmsIou ?? 0.45;
  const l3Iou = opts.l3Iou ?? 0.35;
  const l3Containment = opts.l3Containment ?? 0.6;

  const flat = flattenBandBoxes(bands);
  const unioned = seamUnionBoxes(flat, seamXIou, seamYGap);
  const nmsKept = classAwareNms(unioned, nmsIou);
  const l3Regions = extractLayer3Regions(tokens, caXyStats);
  return dedupAgainstLayer3(nmsKept, l3Regions, l3Iou, l3Containment);
}

function cropRgba(image, bbox) {
  const { data, width, height } = image;
  if (!bbox) return { data: new Uint8ClampedArray(data), width, height };
  const x0 = Math.max(0, Math.min(width, Math.round(bbox[0] * width)));
  const y0 = Math.max(0, Math.min(height, Math.round(bbox[1] * height)));
  const x1 = Math.max(x0 + 1, Math.min(width, Math.round(bbox[2] * width)));
  const y1 = Math.max(y0 + 1, Math.min(height, Math.round(bbox[3] * height)));
  const cw = x1 - x0;
  const ch = y1 - y0;
  const out = new Uint8ClampedArray(cw * ch * 4);
  for (let y = 0; y < ch; y++) {
    const srcStart = ((y0 + y) * width + x0) * 4;
    out.set(data.subarray(srcStart, srcStart + cw * 4), y * cw * 4);
  }
  return { data: out, width: cw, height: ch };
}

function rotateRgbaUpright(img, orientationDeg) {
  const deg = ((Math.round(orientationDeg) % 360) + 360) % 360;
  const { data, width, height } = img;
  if (deg === 90) {
    // Inverse of 90 deg CW: rot90 CCW -> dstY = width - 1 - x, dstX = y
    const outW = height;
    const outH = width;
    const out = new Uint8ClampedArray(outW * outH * 4);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const dstY = width - 1 - x;
        const dstX = y;
        const s = (y * width + x) * 4;
        const d = (dstY * outW + dstX) * 4;
        out[d] = data[s];
        out[d + 1] = data[s + 1];
        out[d + 2] = data[s + 2];
        out[d + 3] = data[s + 3];
      }
    }
    return { data: out, width: outW, height: outH };
  }
  if (deg === 270) {
    // Inverse of 270 deg CW: rot90 CW -> dstY = x, dstX = height - 1 - y
    const outW = height;
    const outH = width;
    const out = new Uint8ClampedArray(outW * outH * 4);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const dstY = x;
        const dstX = height - 1 - y;
        const s = (y * width + x) * 4;
        const d = (dstY * outW + dstX) * 4;
        out[d] = data[s];
        out[d + 1] = data[s + 1];
        out[d + 2] = data[s + 2];
        out[d + 3] = data[s + 3];
      }
    }
    return { data: out, width: outW, height: outH };
  }
  return { data: new Uint8ClampedArray(data), width, height };
}

function estimate5LineCombConf(ink, width, height, spPx) {
  if (height < Math.round(4 * spPx) + 2 || width < 8 || spPx <= 1) return 0;
  const rowDensity = new Float32Array(height);
  for (let y = 0; y < height; y++) {
    let cnt = 0;
    const off = y * width;
    for (let x = 0; x < width; x++) cnt += ink[off + x];
    rowDensity[y] = cnt / width;
  }
  const maxY0 = height - 1 - Math.round(4 * spPx);
  let best = 0;
  for (let y0 = 0; y0 <= maxY0; y0++) {
    let lineSum = 0;
    let valleySum = 0;
    for (let k = 0; k < 5; k++) {
      const yr = Math.min(height - 1, Math.max(0, Math.round(y0 + k * spPx)));
      let peak = rowDensity[yr];
      if (yr > 0 && rowDensity[yr - 1] > peak) peak = rowDensity[yr - 1];
      if (yr + 1 < height && rowDensity[yr + 1] > peak) peak = rowDensity[yr + 1];
      lineSum += peak;
      if (k < 4) {
        const yv = Math.min(height - 1, Math.max(0, Math.round(y0 + (k + 0.5) * spPx)));
        valleySum += rowDensity[yv];
      }
    }
    const sc = lineSum / 5 - valleySum / 4;
    if (sc > best) best = sc;
  }
  return Math.max(0, Math.min(1, best));
}

export function extractCleanOcrCrop(image, region = null, spPx = 12.0, opts = {}) {
  const cropped = cropRgba(image, region?.bbox ?? null);
  const orient = opts.orientationDeg ?? region?.orientation_deg ?? 0;
  const upright = rotateRgbaUpright(cropped, orient);
  const { data, width, height } = upright;
  const inkThresh = opts.inkThresh ?? 160;

  const ink = new Uint8Array(width * height);
  let inkCount = 0;
  let bgSum = 0;
  let bgCount = 0;
  for (let i = 0; i < width * height; i++) {
    const p = i * 4;
    const g = (data[p] + data[p + 1] + data[p + 2]) / 3;
    if (g < inkThresh) {
      ink[i] = 1;
      inkCount += 1;
    } else {
      bgSum += g;
      bgCount += 1;
    }
  }

  const effCombConf = opts.combConf !== undefined && opts.combConf !== null
    ? Number(opts.combConf)
    : estimate5LineCombConf(ink, width, height, spPx);

  let staffLinesRemoved = false;
  if (effCombConf >= 0.25 && inkCount > 0) {
    const maxVRun = Math.max(2, Math.round(0.32 * spPx));
    const minHRun = Math.max(10, Math.round(2.0 * spPx));

    // 1D horizontal opening mask
    const hOpen = new Uint8Array(width * height);
    let anyH = false;
    for (let y = 0; y < height; y++) {
      const off = y * width;
      let x = 0;
      while (x < width) {
        if (!ink[off + x]) {
          x += 1;
          continue;
        }
        const s = x;
        while (x < width && ink[off + x]) x += 1;
        if (x - s >= minHRun) {
          hOpen.fill(1, off + s, off + x);
          anyH = true;
        }
      }
    }

    if (anyH) {
      const vRun = new Int32Array(width * height);
      for (let x = 0; x < width; x++) {
        let y = 0;
        while (y < height) {
          if (!ink[y * width + x]) {
            y += 1;
            continue;
          }
          const s = y;
          while (y < height && ink[y * width + x]) y += 1;
          const len = y - s;
          for (let yy = s; yy < y; yy++) vRun[yy * width + x] = len;
        }
      }

      const bgVal = bgCount > 0 ? Math.round(bgSum / bgCount) : 255;
      for (let i = 0; i < width * height; i++) {
        if (hOpen[i] && vRun[i] > 0 && vRun[i] <= maxVRun) {
          const p = i * 4;
          data[p] = bgVal;
          data[p + 1] = bgVal;
          data[p + 2] = bgVal;
          staffLinesRemoved = true;
        }
      }
    }
  }

  let preserved = 0;
  let expected = 0;
  if (Array.isArray(opts.expectedPreserveCoords)) {
    expected = opts.expectedPreserveCoords.length;
    for (const [y, x] of opts.expectedPreserveCoords) {
      const p = (y * width + x) * 4;
      const g = (data[p] + data[p + 1] + data[p + 2]) / 3;
      if (g < inkThresh) preserved += 1;
    }
  }

  return {
    data,
    width,
    height,
    upright_deg: 0,
    comb_conf: effCombConf,
    staff_lines_removed: staffLinesRemoved,
    crossbar_pixels_preserved: preserved,
    expected_crossbar_pixels: expected,
  };
}
