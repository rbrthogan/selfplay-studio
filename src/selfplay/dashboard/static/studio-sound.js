// Build each contact from the board's resonances and a little filtered noise.
// One short mono buffer per move lets the audio clock time the bounce, dial
// and finish together, and leaves just one sound to fade when scrubbing.
const audioType = () => globalThis.AudioContext || globalThis.webkitAudioContext;
const rate = 24000;
const bounded = (x, lo, hi) => Math.min(hi, Math.max(lo, Number.isFinite(x) ? x : 0));

// Modes are [frequency in Hz, relative level, time to decay by 1/e].
const rebound = [
  [320, 0.73, 0.017],
  [767, 0.4, 0.009],
];
const spring = [
  [712, 0.6, 0.009],
  [1721, 0.52, 0.004],
];
const notch = [
  [305, 0.8, 0.023],
  [658, 0.72, 0.012],
  [1814, 0.28, 0.007],
];
const finish = [
  [148, 0.9, 0.066],
  [313, 0.5, 0.041],
  [521, 0.39, 0.03],
];

function contact(context, { game, frame, speed, win }, turn) {
  const glazed = frame?.player === 1;
  let seed = Math.imul(frame?.action_id | 0, 0x9e3779b1) ^ (glazed ? 18721 : 11083);
  const noise = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
    return seed / 2147483648;
  };
  const pitch = (glazed ? 1.078 : 0.955) * (1 + 0.031 * noise());
  const length = turn + (win ? 0.34 : 0.22);
  const buffer = context.createBuffer(1, Math.ceil(rate * length), rate);
  const data = buffer.getChannelData(0);

  // The head bends down slightly on contact. Two one-pole filters shape
  // the grit between the sharp transient and the softer body of the knock.
  function strike(at, weight, modes, grit) {
    const start = Math.round(at * rate);
    const span = Math.max(...modes.map(([, , decay]) => decay)) * 7;
    let fast = 0,
      slow = 0;
    for (let i = start; i < data.length; i++) {
      const t = (i - start) / rate;
      if (t >= span) break;
      fast += 0.65 * (noise() - fast);
      slow += 0.12 * (fast - slow);
      const phase = 2 * Math.PI * pitch * (t + 0.00046 * (1 - Math.exp(-t / 0.007)));
      let tone = grit * (fast - slow) * Math.exp(-t / 0.006);
      for (const [hz, level, decay] of modes) tone += level * Math.exp(-t / decay) * Math.sin(hz * phase);
      data[i] += weight * (1 - Math.exp(-t / 0.00038)) * tone * Math.min(1, (span - t) * 200);
    }
  }

  const piece = [
    [116, 0.54, 0.046],
    [197, 0.84, 0.035],
    [332, 0.56, 0.026],
    [592, 0.36, 0.018],
    [1086, glazed ? 0.32 : 0.2, 0.012],
    [2338, 0.16, 0.005],
  ];
  strike(0, 1, piece, 1.4);
  if (game === "connect4") strike(0.038, 0.24, rebound, 0.8);
  if (turn > 0) {
    if (turn > 0.1) strike(turn - 0.097, 0.23, spring, 1.1);
    strike(turn, 0.6, notch, 0.82);
  }
  // The winning move brings out a little more of the table's low resonance.
  if (win) strike(turn + 0.017, 0.72, finish, 0.36);

  let peak = 0;
  for (let i = 0; i < data.length; i++) peak = Math.max(peak, Math.abs(data[i]));
  const level = (win ? 0.184 : 0.145) / Math.max(1, peak) / Math.sqrt(bounded(speed, 1, 8));
  for (let i = 0; i < data.length; i++)
    data[i] *= level * Math.min(1, (data.length - 1 - i) / (rate * 0.01));
  return buffer;
}

export class TableSound {
  enabled = false;

  static supported() {
    return typeof audioType() === "function";
  }

  // Construct or resume inside the user's gesture, including on mobile Safari.
  async setEnabled(on) {
    this.cancel();
    this.enabled = false;
    if (on && TableSound.supported()) {
      let context, timer;
      try {
        const Audio = audioType();
        if (!this.context || this.context.state === "closed") this.context = new Audio();
        context = this.context;
        if (context.state !== "running") {
          // A browser can leave resume() pending if audio output is blocked.
          await Promise.race([
            context.resume(),
            new Promise((done) => {
              timer = setTimeout(done, 1500);
            }),
          ]);
        }
      } catch {
        // Output devices and site permissions can change mid-replay.
      } finally {
        clearTimeout(timer);
      }
      if (context && context !== this.context) return this.enabled;
      this.enabled = context?.state === "running";
    }
    if (!this.enabled && this.context) {
      const old = this.context;
      this.context = null;
      // Leave enough time for the cancellation fade before releasing the device.
      setTimeout(async () => {
        try {
          await old.close?.();
        } catch {
          /* Already closed. */
        }
      }, 50);
    }
    return this.enabled;
  }

  cancel() {
    const active = this.active;
    if (!active) return;
    this.active = null;
    const { source, gain, start } = active;
    const now = this.context.currentTime;
    try {
      if (start > now) source.stop(now);
      else {
        gain.setValueAtTime(1, now);
        gain.linearRampToValueAtTime(0, now + 0.006);
        source.stop(now + 0.007);
      }
    } catch {
      /* Already ended or the context closed. */
    }
  }

  place(options) {
    const context = this.context;
    if (!this.enabled || context?.state !== "running" || globalThis.document?.hidden) return;
    this.cancel();
    try {
      const delay = bounded(options.delay, 0, 1);
      const turn = bounded(options.rotation - delay, 0, 1);
      const source = context.createBufferSource();
      source.buffer = contact(context, options, turn);
      const fade = context.createGain();
      source.connect(fade);
      if (context.createStereoPanner) {
        const stereo = context.createStereoPanner();
        stereo.pan.value = 0.62 * bounded(options.pan, -1, 1);
        fade.connect(stereo);
        stereo.connect(context.destination);
      } else fade.connect(context.destination);
      source.onended = () => {
        if (this.active?.source === source) this.active = null;
      };
      const start = context.currentTime + delay;
      source.start(start);
      this.active = { source, gain: fade.gain, start };
    } catch {
      // The audio device may disappear while the game keeps running.
    }
  }
}
