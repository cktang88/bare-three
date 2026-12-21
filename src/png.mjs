// Minimal RGBA8 PNG encoder on node:zlib (Node, Bun and Deno all provide it). "Up" filter, fast deflate.
import zlib from 'node:zlib';

const CRC = new Int32Array(256);
for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; CRC[n] = c; }
function crc32js(buf, start, end) { let c = -1; for (let i = start; i < end; i++) c = CRC[(c ^ buf[i]) & 0xff] ^ (c >>> 8); return (c ^ -1) >>> 0; }
// zlib.crc32 (Node >= 20.15 / 22.2) runs native; fall back to the table version elsewhere
const crc32 = typeof zlib.crc32 === 'function' ? (buf, start, end) => zlib.crc32(buf.subarray(start, end)) >>> 0 : crc32js;

/**
 * Encode RGBA8 pixels (row 0 = top) as a PNG. `level` is the deflate level: 1 (default) is about 35% faster
 * than 3 for about 7% larger files on rendered images.
 * @param {Uint8Array|Uint8ClampedArray} rgba
 * @returns {Uint8Array}
 */
export function encodePNG(rgba, w, h, level = 1) {
  const row = w * 4, raw = new Uint8Array((row + 1) * h);
  // Up filter, 4 bytes at a time (SWAR): per-byte (a - b) mod 256 without borrows crossing byte lanes
  const aligned = (rgba.byteOffset & 3) === 0;
  const src32 = aligned ? new Uint32Array(rgba.buffer, rgba.byteOffset, (w * h) | 0) : null;
  const tmp32 = new Uint32Array(w), tmp8 = new Uint8Array(tmp32.buffer);
  for (let y = 0; y < h; y++) {
    const o = y * (row + 1), s = y * row; raw[o] = 2; // Up
    if (y === 0) { raw.set(rgba.subarray(s, s + row), o + 1); continue; }
    if (src32) {
      const cur = y * w, prev = cur - w;
      for (let i = 0; i < w; i++) {
        const a = src32[cur + i], b = src32[prev + i];
        tmp32[i] = ((a | 0x80808080) - (b & 0x7f7f7f7f)) ^ ((a ^ ~b) & 0x80808080);
      }
      raw.set(tmp8, o + 1);
    } else for (let i = 0; i < row; i++) raw[o + 1 + i] = (rgba[s + i] - rgba[s - row + i]) & 0xff;
  }
  const idat = zlib.deflateSync(raw, { level });
  const chunks = [];
  const chunk = (type, data) => {
    const b = new Uint8Array(12 + data.length), dv = new DataView(b.buffer);
    dv.setUint32(0, data.length); for (let i = 0; i < 4; i++) b[4 + i] = type.charCodeAt(i);
    b.set(data, 8); dv.setUint32(8 + data.length, crc32(b, 4, 8 + data.length)); chunks.push(b);
  };
  const ihdr = new Uint8Array(13), dv = new DataView(ihdr.buffer);
  dv.setUint32(0, w); dv.setUint32(4, h); ihdr[8] = 8; ihdr[9] = 6;
  chunk('IHDR', ihdr); chunk('IDAT', idat); chunk('IEND', new Uint8Array(0));
  const sig = [137, 80, 78, 71, 13, 10, 26, 10], len = 8 + chunks.reduce((a, c) => a + c.length, 0);
  const outb = new Uint8Array(len); outb.set(sig); let p = 8; for (const c of chunks) { outb.set(c, p); p += c.length; }
  return outb;
}

/**
 * Decode a PNG (8-bit greyscale / grey+alpha / RGB / RGBA / palette, non-interlaced) to RGBA8.
 * Handy in Node, where three's TextureLoader cannot decode images: build a DataTexture from the result.
 *   const { width, height, data } = decodePNG(fs.readFileSync('albedo.png'));
 *   const tex = new THREE.DataTexture(data, width, height); tex.flipY = true; tex.needsUpdate = true;
 */
export function decodePNG(buf) {
  const b = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  let p = 8, w = 0, h = 0, depth = 0, ctype = 0, interlace = 0, palette = null, trns = null;
  const idat = [];
  while (p < b.length) {
    const len = dv.getUint32(p), type = String.fromCharCode(b[p + 4], b[p + 5], b[p + 6], b[p + 7]), d = b.subarray(p + 8, p + 8 + len);
    if (type === 'IHDR') { w = dv.getUint32(p + 8); h = dv.getUint32(p + 12); depth = d[8]; ctype = d[9]; interlace = d[12]; }
    else if (type === 'PLTE') palette = d;
    else if (type === 'tRNS') trns = d;
    else if (type === 'IDAT') idat.push(d);
    else if (type === 'IEND') break;
    p += 12 + len;
  }
  if (depth !== 8 || interlace) throw new Error(`decodePNG: only 8-bit non-interlaced PNGs (got depth ${depth}, interlace ${interlace})`);
  const ch = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }[ctype];
  const total = idat.reduce((a, c) => a + c.length, 0), z = new Uint8Array(total); let o = 0; for (const c of idat) { z.set(c, o); o += c.length; }
  const raw = zlib.inflateSync(z), stride = w * ch, img = new Uint8Array(h * stride);
  for (let y = 0; y < h; y++) {
    const f = raw[y * (stride + 1)], src = y * (stride + 1) + 1, dst = y * stride;
    for (let x = 0; x < stride; x++) {
      const a = x >= ch ? img[dst + x - ch] : 0, up = y ? img[dst - stride + x] : 0, ul = y && x >= ch ? img[dst - stride + x - ch] : 0;
      let v = raw[src + x];
      if (f === 1) v += a; else if (f === 2) v += up; else if (f === 3) v += (a + up) >> 1;
      else if (f === 4) { const pp = a + up - ul, pa = Math.abs(pp - a), pb = Math.abs(pp - up), pc = Math.abs(pp - ul); v += pa <= pb && pa <= pc ? a : pb <= pc ? up : ul; }
      img[dst + x] = v & 255;
    }
  }
  const out = new Uint8Array(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    const s = i * ch, d = i * 4;
    if (ctype === 6) { out[d] = img[s]; out[d + 1] = img[s + 1]; out[d + 2] = img[s + 2]; out[d + 3] = img[s + 3]; }
    else if (ctype === 2) { out[d] = img[s]; out[d + 1] = img[s + 1]; out[d + 2] = img[s + 2]; out[d + 3] = 255; }
    else if (ctype === 0) { out[d] = out[d + 1] = out[d + 2] = img[s]; out[d + 3] = 255; }
    else if (ctype === 4) { out[d] = out[d + 1] = out[d + 2] = img[s]; out[d + 3] = img[s + 1]; }
    else { const k = img[s]; out[d] = palette[k * 3]; out[d + 1] = palette[k * 3 + 1]; out[d + 2] = palette[k * 3 + 2]; out[d + 3] = trns && k < trns.length ? trns[k] : 255; }
  }
  return { width: w, height: h, data: out };
}
