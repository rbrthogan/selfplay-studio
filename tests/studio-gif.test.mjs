import test from "node:test";
import { strict as assert } from "node:assert";
import { ReplayColors, ReplayGIF } from "../src/selfplay/dashboard/static/studio-gif.js";
import { clipRange } from "../src/selfplay/dashboard/static/studio-print.js";

test("the bounded GIF range always contains the selected move or opening", () => {
  assert.equal(clipRange(1, 0), null);
  for (const size of [2, 26, 43, 44, 161, 256, 500]) {
    for (let i = 0; i < size; i++) {
      const { first, last } = clipRange(size, i);
      assert.equal(last - first + 1, Math.min(size - 1, 42));
      assert(first > 0 && last < size && i >= first - 1 && i <= last);
    }
  }
});

test("opaque paper, black and the transparent delta index remain distinct", () => {
  const colors = new ReplayColors();
  const base = Uint8Array.of(0, 0, 0, 255, 255, 255, 255, 255, 1, 1, 1, 255);
  colors.sample(base);
  const bytes = colors.prepare();
  assert.equal(bytes.length, 768);
  assert.deepEqual([...colors.map(base)], [1, 2, 1]);
  assert.deepEqual([...colors.map(Uint8Array.of(17, 17, 17, 255, 226, 226, 226, 255))], [1, 2]);
});

function blocks(bytes) {
  const u16 = (at) => bytes.readUInt16LE(at);
  assert.equal(bytes.subarray(0, 6).toString(), "GIF89a");
  assert.equal(bytes.subarray(784, 795).toString(), "NETSCAPE2.0");
  assert.equal(u16(797), 0);
  let i = 800;
  const frames = [];
  while (bytes[i] !== 0x3b) {
    assert.deepEqual([...bytes.subarray(i, i + 4)], [0x21, 0xf9, 4, 5]);
    const delay = u16(i + 4);
    assert.equal(bytes[i + 8], 0x2c);
    const rect = [9, 11, 13, 15].map((offset) => u16(i + offset));
    frames.push({ delay, rect });
    assert.equal(bytes[i + 18], 8);
    i += 19;
    while (bytes[i]) i += bytes[i] + 1;
    i++;
    assert(i < bytes.length);
  }
  assert.equal(i, bytes.length - 1);
  return frames;
}

test("GIF deltas cover both removals and additions, including a held frame", async () => {
  const colors = new ReplayColors();
  const a = new Uint8Array(4 * 5 * 4).fill(255);
  a.fill(0, 4 * 6, 4 * 6 + 3);
  colors.sample(a);
  const gif = new ReplayGIF(5, 4, colors);
  assert.throws(() => gif.finish(), /Empty/);
  assert.throws(() => gif.append(a, 0), /Invalid/);
  assert.throws(() => gif.append(a.slice(1), 5), /Invalid/);
  gif.append(a, 25);
  a.fill(255, 4 * 6, 4 * 6 + 3);
  a.fill(0, 4 * 13, 4 * 13 + 3);
  gif.append(a, 4);
  gif.append(a, 95);
  const blob = gif.finish();
  assert.equal(blob.type, "image/gif");
  assert.deepEqual(blocks(Buffer.from(await blob.arrayBuffer())), [
    { delay: 25, rect: [0, 0, 5, 4] },
    { delay: 4, rect: [1, 1, 3, 2] },
    { delay: 95, rect: [0, 0, 1, 1] },
  ]);
});
