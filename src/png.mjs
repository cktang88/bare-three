// Minimal RGBA8 PNG encoder on node:zlib (Node, Bun and Deno all provide it). "Up" filter, fast deflate.
import zlib from 'node:zlib';

const CRC = new Int32Array(256);
for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; CRC[n] = c; }
function crc32(buf, start, end) { let c = -1; for (let i = start; i < end; i++) c = CRC[(c ^ buf[i]) & 0xff] ^ (c >>> 8); return (c ^ -1) >>> 0; }

export function encodePNG(rgba, w, h, level = 3) {
  const row = w * 4, raw = new Uint8Array((row + 1) * h);
  for (let y = 0; y < h; y++) {
    const o = y * (row + 1), s = y * row; raw[o] = 2; // Up
    if (y === 0) raw.set(rgba.subarray(s, s + row), o + 1);
    else for (let i = 0; i < row; i++) raw[o + 1 + i] = (rgba[s + i] - rgba[s - row + i]) & 0xff;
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
