import test from "node:test";
import assert from "node:assert/strict";
import { TableSound } from "../src/selfplay/dashboard/static/studio-sound.js";

// In-memory Web Audio stand-in. No access to a browser or an output device.
class Audio {
  static instances = 0;
  state = "suspended";
  currentTime = 3;
  constructor() {
    Audio.instances++;
  }
  resume() {
    this.state = "running";
  }
  close() {
    this.state = "closed";
  }
  createBuffer(channels, size, rate) {
    assert.equal(channels, 1);
    const data = new Float32Array(size);
    return { getChannelData: () => data, sampleRate: rate };
  }
  createGain() {
    this.gain = {
      setValueAtTime(value) {
        this.level = value;
      },
      linearRampToValueAtTime(value, at) {
        this.ramp = [value, at];
      },
    };
    return { gain: this.gain, connect() {} };
  }
  createBufferSource() {
    this.source = {
      connect() {},
      start(at) {
        this.on = at;
      },
      stop(at) {
        this.off = at;
      },
    };
    return this.source;
  }
  createStereoPanner() {
    this.pan = {};
    return { pan: this.pan, connect() {} };
  }
}
function setup(t, Type = Audio, webkit = false) {
  const name = webkit ? "webkitAudioContext" : "AudioContext";
  globalThis[name] = Type;
  t.after(() => delete globalThis[name]);
  return new TableSound();
}

const base = { game: "connect4", frame: { player: 0, action_id: 3 }, pan: -1 };
function peak(data) {
  return data.reduce((p, x) => Math.max(p, Math.abs(x)), 0);
}

test("muted until a gesture, mono fallback and permission failures", async (t) => {
  const count = Audio.instances;
  const sound = setup(t, Audio, true);
  assert(TableSound.supported());
  sound.place(base);
  assert.equal(Audio.instances, count);
  assert.equal(await sound.setEnabled(true), true);
  const c = sound.context;
  c.createStereoPanner = null;
  sound.place({ ...base, delay: 0.26 });
  assert.equal(c.source.on, 3.26);
  assert.equal(await sound.setEnabled(false), false);
  assert.equal(c.source.off, 3);
  assert.equal(sound.enabled, false);
  const blocked = setup(
    t,
    class extends Audio {
      async resume() {
        throw new Error("blocked");
      }
    },
  );
  assert.equal(await blocked.setEnabled(true), false);
  assert.doesNotThrow(() => blocked.place(base));
});

test("a late gesture permission cannot turn sound back on after mute", async (t) => {
  let resume;
  const sound = setup(
    t,
    class extends Audio {
      resume() {
        return new Promise((ok) => {
          resume = () => {
            this.state = "running";
            ok();
          };
        });
      }
    },
  );
  const enable = sound.setEnabled(true);
  assert.equal(await sound.setEnabled(false), false);
  resume();
  assert.equal(await enable, false);
  assert.equal(sound.enabled, false);
});

test("cancel fades the current piece and an old ending cannot kill the next one", async (t) => {
  const sound = setup(t);
  await sound.setEnabled(true);
  sound.place(base);
  const c = sound.context;
  const { source, gain, pan } = c;
  assert(pan.value < 0 && pan.value > -1);
  sound.place({ ...base, pan: 1 });
  assert(c.pan.value > 0);
  assert.deepEqual(gain.ramp, [0, 3.006]);
  assert.equal(source.off, 3.007);
  source.onended();
  sound.cancel();
  assert.equal(c.source.off, 3.007);
  assert.doesNotThrow(() => sound.cancel());
});

test("damped contacts repeat exactly, vary by action and player, and stay quiet", async (t) => {
  const sound = setup(t);
  await sound.setEnabled(true);
  function render(options = {}) {
    sound.place({ ...base, ...options });
    const { buffer } = sound.context.source;
    const wave = buffer.getChannelData(0);
    assert.equal(wave[0], 0);
    assert(Math.abs(wave.at(-1)) === 0);
    assert(peak(wave) > 0.03 && peak(wave) < 0.185);
    assert(Math.abs(wave.reduce((a, b) => a + b) / wave.length) < 0.001);
    return wave;
  }
  const main = render();
  assert.deepEqual(main, render());
  for (const frame of [
    { player: 1, action_id: 3 },
    { player: 0, action_id: 4 },
  ])
    assert.notDeepEqual(main, render({ frame }));
  assert(peak(render({ speed: 8 })) < peak(main) / 2);
  assert(render({ win: true }).length > main.length);
  const ring = render({ game: "designed", delay: 0.08, rotation: 0.32 });
  const hz = sound.context.source.buffer.sampleRate;
  assert(Math.abs(ring.length / hz - 0.46) < 0.0001);
  const window = (a, b) => ring.slice(Math.round(a * hz), Math.round(b * hz));
  assert(peak(window(0.24, 0.26)) > 3 * peak(window(0.21, 0.24)));
});
