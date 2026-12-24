// A GIF89a writer for opaque, flat artwork. Build a single palette for the
// whole replay so identical pixels have identical indices throughout. Index
// zero is reserved for transparent, unchanged pixels in later frames.
const bucket = (rgba, p) => ((rgba[p] >> 3) << 10) | ((rgba[p + 1] >> 3) << 5) | (rgba[p + 2] >> 3);

export class ReplayColors {
  constructor() {
    this.counts = new Map();
    this.colors = new Uint8Array(256 * 3);
    this.index = new Uint8Array(1 << 15);
  }

  sample(rgba) {
    const { counts } = this;
    for (let i = 0; i < rgba.length; i += 4) {
      const key = bucket(rgba, i);
      let bin = counts.get(key);
      if (!bin) {
        bin = [0, 0, 0, 0, key];
        counts.set(key, bin);
      }
      bin[0]++;
      bin[1] += rgba[i];
      bin[2] += rgba[i + 1];
      bin[3] += rgba[i + 2];
    }
  }

  prepare() {
    if (!this.counts.size) throw new Error("Missing replay colors.");
    const bins = Array.from(this.counts.values())
      .sort((a, b) => b[0] - a[0])
      .slice(0, 255);
    this.counts.clear();
    this.size = bins.length;
    bins.forEach(([n, r, g, b, key], i) => {
      this.index[key] = i + 1;
      this.colors.set([Math.round(r / n), Math.round(g / n), Math.round(b / n)], 3 * (i + 1));
    });
    return this.colors;
  }

  map(rgba) {
    const { index, colors } = this;
    const pixels = new Uint8Array(rgba.length / 4);
    for (let i = 0, j = 0; i < rgba.length; i += 4, j++) {
      const key = bucket(rgba, i);
      if (!index[key]) {
        let d = Infinity;
        for (let p = 3; p <= 3 * this.size; p += 3) {
          const dist =
            (colors[p] - rgba[i]) ** 2 +
            (colors[p + 1] - rgba[i + 1]) ** 2 +
            (colors[p + 2] - rgba[i + 2]) ** 2;
          if (dist < d) {
            d = dist;
            index[key] = p / 3;
          }
        }
      }
      pixels[j] = index[key];
    }
    return pixels;
  }
}

// GIF's LZW dictionary begins with 256 byte values, clear and end. Codes
// are little-endian bit sequences and grow one code later than the writer's
// table because the decoder has not read the next prefix yet.
function compress(indices) {
  const clear = 256,
    end = 257,
    table = new Map();
  let next = 258,
    width = 9,
    value = 0,
    bits = 0;
  const bytes = [];
  const emit = (code) => {
    value |= code << bits;
    bits += width;
    while (bits >= 8) {
      bytes.push(value & 255);
      value >>>= 8;
      bits -= 8;
    }
  };
  emit(clear);
  let prefix = indices[0];
  for (let i = 1; i < indices.length; i++) {
    const byte = indices[i],
      pair = prefix * 256 + byte;
    const hit = table.get(pair);
    if (hit !== undefined) {
      prefix = hit;
      continue;
    }
    emit(prefix);
    if (next === 4096) {
      emit(clear);
      table.clear();
      next = 258;
      width = 9;
    } else {
      if (next === 1 << width) width++;
      table.set(pair, next++);
    }
    prefix = byte;
  }
  emit(prefix);
  if (width < 12 && next === 1 << width) width++;
  emit(end);
  if (bits) bytes.push(value & 255);
  const blocks = new Uint8Array(2 + bytes.length + Math.ceil(bytes.length / 255));
  blocks[0] = 8;
  let p = 1;
  for (let i = 0; i < bytes.length; i += 255) {
    const block = bytes.slice(i, i + 255);
    blocks[p++] = block.length;
    blocks.set(block, p);
    p += block.length;
  }
  return blocks;
}

function difference(frame, previous, w, h) {
  if (!previous) return [0, 0, w, h, frame];
  let x0 = w,
    y0 = h,
    x1 = -1,
    y1 = -1;
  for (let i = 0; i < frame.length; i++) {
    if (frame[i] === previous[i]) continue;
    const x = i % w,
      y = Math.floor(i / w);
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    y1 = y;
  }
  // An unchanged board can still hold for a different length of time.
  if (x1 < 0) return [0, 0, 1, 1, new Uint8Array(1)];
  const width = x1 - x0 + 1,
    height = y1 - y0 + 1;
  const diff = new Uint8Array(width * height);
  let p = 0;
  for (let y = y0; y <= y1; y++) {
    for (let i = y * w + x0, stop = i + width; i < stop; i++, p++)
      if (frame[i] !== previous[i]) diff[p] = frame[i];
  }
  return [x0, y0, width, height, diff];
}

const word = (n) => [n & 255, n >>> 8];

export class ReplayGIF {
  constructor(width, height, colors) {
    this.width = width;
    this.height = height;
    this.colors = colors;
    this.parts = [
      "GIF89a",
      Uint8Array.of(...word(width), ...word(height), 0xf7, 0, 0),
      colors.prepare(),
      Uint8Array.of(0x21, 0xff, 11),
      "NETSCAPE2.0",
      Uint8Array.of(3, 1, 0, 0, 0),
    ];
  }
  append(rgba, delay) {
    if (
      rgba.length !== 4 * this.width * this.height ||
      !Number.isInteger(delay) ||
      delay < 2 ||
      delay > 65535
    )
      throw new Error("Invalid replay frame.");
    const pixels = this.colors.map(rgba);
    const [x, y, w, h, frame] = difference(pixels, this.last, this.width, this.height);
    this.parts.push(
      Uint8Array.of(
        0x21,
        0xf9,
        4,
        5,
        ...word(delay),
        0,
        0,
        0x2c,
        ...word(x),
        ...word(y),
        ...word(w),
        ...word(h),
        0,
      ),
      compress(frame),
    );
    this.last = pixels;
  }
  finish() {
    if (!this.last) throw new Error("Empty replay.");
    return new Blob([...this.parts, Uint8Array.of(0x3b)], { type: "image/gif" });
  }
}
