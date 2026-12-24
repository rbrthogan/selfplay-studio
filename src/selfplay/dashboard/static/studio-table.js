// An on-demand tabletop. Coordinates are in units of one grid spacing.
// The board, wells and pieces are geometry. There are no scene images or remote assets.
import * as T from "./studio-three.js";
import { gobblets, gobbletDuration, radius, height } from "./studio-gobblet.js";
import { defaultFinish, slideDuration, slideProgress, stoneColor, transition } from "./studio-position.js";
import { winningPattern } from "./studio-delight.js";
import { dialMarks, drawDial, pointerArt, ringBoard, ringSteps } from "./studio-rings.js";

const TAU = 2 * Math.PI;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const rad = (x) => (x * Math.PI) / 180;
const counterTop = (kind) => (kind === "go" ? 0.374 : kind === "grid" ? 0.336 : 0.168);
const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const vertex = `
  varying vec3 vPoint;
  varying vec3 vNormal;
  varying vec3 vLocal;
  #ifdef REVERSIBLE
    varying float vFace;
  #endif
  attribute float occlusion;
  varying float vOcclusion;
  void main(){
    vec4 p = vec4(position,1.);
    vec3 n = normal;
    #ifdef USE_INSTANCING
      p = instanceMatrix * p;
      n = mat3(instanceMatrix) * n;
    #endif
    #ifdef REVERSIBLE
      vFace = position.z;
    #endif
    vLocal = p.xyz;
    vPoint = (modelViewMatrix * p).xyz;
    vNormal = normalize(normalMatrix * n);
    vOcclusion = occlusion;
    gl_Position = projectionMatrix * vec4(vPoint,1.);
  }
`;
const fragment = `
  varying vec3 vPoint;
  varying vec3 vNormal;
  varying vec3 vLocal;
  varying float vOcclusion;
  uniform vec3 tone;
  #ifdef REVERSIBLE
    varying float vFace;
    uniform vec3 reverseTone;
  #endif
  uniform float gloss;
  uniform float holes;
  uniform vec2 grid;
  uniform float grain;
  float noise(vec2 p){
    vec3 p3=fract(vec3(p.xyx)*.1031);
    p3+=dot(p3,p3.yzx+33.33);
    return fract((p3.x+p3.y)*p3.z);
  }
  void main(){
    if (holes>0. && vLocal.z > -0.003) {
      #ifdef RADIAL
        float az = floor(atan(vLocal.x, vLocal.y)/grid.y+.5)*grid.y;
        if(distance(vLocal.xy,vec2(sin(az),cos(az))*grid.x)<holes) discard;
      #else
        vec2 d=vLocal.xy+grid*.5;
        if(d.x > 0. && d.y > 0. && d.x < grid.x && d.y < grid.y &&
           distance(fract(d),vec2(.5))<holes) discard;
      #endif
    }
    vec3 n=normalize(vNormal);
    vec3 l=normalize(vec3(-.69,.75,.73));
    vec3 eye=isOrthographic ? vec3(0.,0.,1.) : normalize(-vPoint);
    vec3 r=reflect(-eye,n);
    float diffuse = max(dot(n,l),0.);
    float soft = .28 + .095*n.y + .10*n.z - .05*n.x;
    vec3 indirect = vec3(.91,.94,1.)*soft;
    vec3 reflection = vec3(.035,.024,.016)*(1.-n.z);
    vec3 color=tone;
    #ifdef REVERSIBLE
      if(vFace<0.)color=reverseTone;
    #endif
    if(grain>0.){
      float a = vLocal.x*96.0 + .35*sin(vLocal.y * .6 + vLocal.x*7.);
      float stripe=sin(a)+.72*sin(a*2.7+.3*sin(vLocal.y))+.27*cos(a*5.);
      color*= 1.+.037*stripe*grain;
    }
    // A broad overhead softbox and a narrow, cooler secondary strip.
    float softbox=pow(max(0.,dot(r,normalize(vec3(-.50,.95,.40)))),12.);
    float raking=pow(max(0.,dot(r,normalize(vec3(-.49,.62,.62)))),60.);
    float side=pow(max(0.,dot(r,normalize(vec3(1.,.04,-.2)))),14.);
    float specular=gloss*(.20*softbox+.37*raking+.15*side
                    +.094*pow(1.-max(0.,n.z),3.));
    float speckle=noise(gl_FragCoord.xy)-.5;
    float lightFalloff=1.-.016*vLocal.x+.017*vLocal.y;
    vec3 light=color*(indirect+vec3(1.,.968,.915)*diffuse*.75)
              +specular*vec3(1.,.995,.95)+reflection*gloss;
    light*=vOcclusion*lightFalloff*(1.+speckle*.035);
    gl_FragColor=vec4(max(light,vec3(0.)),1.);
    #include <colorspace_fragment>
  }
`;

function material(tone, gloss = 0.18, holes = 0, x = 0, y = 0, grain = 0) {
  return new T.ShaderMaterial({
    vertexShader: vertex,
    fragmentShader: fragment,
    uniforms: {
      tone: { value: new T.Color(tone) },
      gloss: { value: gloss },
      holes: { value: holes },
      grid: { value: new T.Vector2(x, y) },
      grain: { value: grain },
    },
  });
}

// A profile is a series of [radius, height, normal angle, ambient exposure] rings.
// Straight runs between corner arcs allow the same builder to form the tray.
function profileMesh(profile, sides = 64, straightX = 0, straightY = 0) {
  const pos = [],
    normals = [],
    occ = [],
    triangles = [];
  const solid = straightX > 0 || straightY > 0;
  const n = solid ? sides + 4 : sides;
  const sector = sides / 4;
  profile.forEach(([r, z, degrees, ambient = 1], row) => {
    const az = rad(degrees);
    for (let i = 0; i < n; ++i) {
      const k = solid ? Math.floor(i / (sector + 1)) : 0;
      const theta = (TAU * (i - k)) / sides;
      const x = Math.cos(theta),
        y = Math.sin(theta);
      pos.push(r * x + (k === 0 || k === 3 ? 1 : -1) * straightX, r * y + (k < 2 ? 1 : -1) * straightY, z);
      normals.push(x * Math.sin(az), y * Math.sin(az), Math.cos(az));
      occ.push(ambient);
      if (!row) continue;
      const a = (row - 1) * n + i,
        b = (row - 1) * n + ((i + 1) % n);
      triangles.push(a, b, a + n, b, b + n, a + n);
    }
  });
  const g = new T.BufferGeometry();
  g.setAttribute("position", new T.BufferAttribute(new Float32Array(pos), 3));
  g.setAttribute("normal", new T.BufferAttribute(new Float32Array(normals), 3));
  g.setAttribute("occlusion", new T.BufferAttribute(new Float32Array(occ), 1));
  g.setIndex(triangles);
  return g;
}

function caseGeometry(w, h, radius, top, depth, bevel, base = true) {
  const profile = [
    [radius - bevel, top - depth, 120, 0.57],
    [radius - 0.015, top - depth + 0.034, 100, 0.8],
    [radius, top - depth + 0.067, 90, base ? 0.77 : 0.95],
    [radius, top - bevel, 90],
  ];
  for (let i = 1; i <= 8; i++) {
    const a = (90 * i) / 8;
    profile.push([
      radius - bevel + bevel * Math.cos(rad(a)),
      top - bevel + bevel * Math.sin(rad(a)),
      90 - a,
    ]);
  }
  profile.push([0, top, 0]);
  const g = profileMesh(profile, 72, w / 2 - radius, h / 2 - radius);
  // Fill the top between the straight sections.
  const row = (profile.length - 1) * 76;
  const old = Array.from(g.index.array);
  g.setIndex([...old, row, row + 19, row + 38, row, row + 38, row + 57]);
  return g;
}

const socket = [
  [0.489, 0, 0],
  [0.475, -0.002, -14],
  [0.459, -0.008, -30, 0.97],
  [0.444, -0.02, -51, 0.93],
  [0.434, -0.038, -71, 0.87],
  [0.43, -0.058, -88, 0.8],
  [0.43, -0.137, -90, 0.66],
  [0.427, -0.172, -74, 0.59],
  [0.418, -0.196, -52, 0.49],
  [0.405, -0.211, -30, 0.49],
  [0.39, -0.22, -9, 0.52],
  [0.373, -0.222, 0, 0.6],
  [0.33, -0.222, 0, 0.69],
  [0.2, -0.222, 0, 0.74],
  [0, -0.222, 0, 0.75],
];
const disc = [
  [0.36, -0.195, 135, 0.2],
  [0.394, -0.155, 99, 0.29],
  [0.4, -0.08, 90, 0.38],
  [0.4, 0.003, 90, 0.69],
  [0.4, 0.109, 90, 0.97],
  [0.399, 0.121, 78],
  [0.394, 0.135, 65],
  [0.384, 0.149, 45],
  [0.372, 0.158, 29],
  [0.358, 0.162, 12],
  [0.348, 0.163, 2],
  [0.327, 0.164, 0],
  [0.322, 0.163, -19, 0.98],
  [0.317, 0.159, -41, 0.88],
  [0.313, 0.156, -11, 0.8],
  [0.31, 0.156, 9, 0.78],
  [0.306, 0.159, 34, 0.88],
  [0.302, 0.163, 20],
  [0.296, 0.164, 1],
  [0.19, 0.166, 2],
  [0, 0.168, 0],
];
// Reversible discs have two finished faces. A physical half-turn reveals the
// opposite colour without swapping materials halfway through the move.
const face = disc.slice(3);
const reversible = [
  ...face
    .slice()
    .reverse()
    .map(([r, z, a, occ]) => [r, -z, 180 - a, occ]),
  ...face,
];
const smooth = (t) => t * t * (3 - 2 * t);
const pebble = [
  [0.24, 0.011, 109, 0.72],
  [0.34, 0.04, 74, 0.86],
  [0.402, 0.079, 64, 0.92],
  [0.432, 0.12, 81],
  [0.434, 0.147, 90],
  [0.431, 0.174, 77],
  [0.411, 0.22, 57],
  [0.36, 0.274, 40],
  [0.301, 0.311, 25],
  [0.205, 0.347, 15],
  [0.102, 0.368, 7],
  [0, 0.374, 0],
];

function plane(w, h, mat, z = 0) {
  const mesh = new T.Mesh(new T.PlaneGeometry(w, h), mat);
  mesh.position.z = z;
  return mesh;
}
function shadow(w, h, radius) {
  const uniforms = {
    extent: { value: new T.Vector2(w / 2, h / 2) },
    radius: { value: radius },
    direction: { value: new T.Vector2(0.29, -0.23) },
  };
  const mat = new T.ShaderMaterial({
    uniforms,
    transparent: true,
    depthWrite: false,
    vertexShader: `
      varying vec2 uvp;
      void main(){ uvp=position.xy;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }
    `,
    fragmentShader: `
      varying vec2 uvp;
      uniform vec2 extent;
      uniform float radius;
      uniform vec2 direction;
      float distanceToBase(vec2 p){
        vec2 q=abs(p)-(extent-radius);
        return length(max(q,0.))+min(max(q.x,q.y),0.)-radius;
      }
      float penumbra(vec2 shift,float sigma) {
        float s=distanceToBase(uvp-shift)/sigma;
        return .5-.5*s/sqrt(1.+s*s);
      }
      void main(){
        float opacity=.47*penumbra(direction*.18,.092)+.29*penumbra(direction, .17)
                     +.17*penumbra(direction*1.12,.47)+.10*penumbra(direction*1.3,1.);
        gl_FragColor=vec4(.040,.024,.009,clamp(opacity,0.,.86));
        #include <colorspace_fragment>
      }
    `,
  });
  return plane(w + 5.6, h + 5.6, mat, -0.47);
}
function stamps(w, h, cols, rows, kind, ink, game) {
  const c = document.createElement("canvas");
  const unit = Math.min(250, Math.floor(2440 / Math.max(w, h)));
  c.width = Math.floor(w * unit);
  c.height = Math.floor(h * unit);
  const a = c.getContext("2d");
  a.scale(unit, unit);
  a.translate(w / 2, h / 2);
  a.font = "600 .135px Archivo,Onest,sans-serif";
  a.fillStyle = ink;
  a.textAlign = "center";
  a.textBaseline = "middle";
  if (kind === "go" || kind === "grid") {
    a.strokeStyle = ink;
    a.lineWidth = 0.016;
    const floor = kind === "go" ? 0 : 0.5;
    const x = (cols - 1) / 2 + floor,
      y = (rows - 1) / 2 + floor;
    a.beginPath();
    for (let v = -x; v <= x; v++) {
      a.moveTo(v, -y);
      a.lineTo(v, y);
    }
    for (let v = -y; v <= y; v++) {
      a.moveTo(-x, v);
      a.lineTo(x, v);
    }
    a.stroke();
    if (kind === "go")
      for (const [x, y] of [
        [-2, -2],
        [-2, 2],
        [2, -2],
        [2, 2],
        [0, 0],
      ]) {
        a.beginPath();
        a.arc(x, y, 0.082, 0, TAU);
        a.fill();
      }
  }
  for (let col = 0; col < cols; col++) {
    const x = col - (cols - 1) / 2;
    a.fillText(kind === "go" ? "ABCDEFGHJ"[col] : String.fromCharCode(65 + col), x, -h / 2 + 0.24);
  }
  for (let row = 0; row < rows; row++) {
    const y = row - (rows - 1) / 2;
    a.fillText(String(game === "tictactoe" || game === "othello" ? row + 1 : rows - row), -w / 2 + 0.24, y);
  }
  // Alignment marks, screen printed directly on the housing.
  a.lineWidth = 0.012;
  a.strokeStyle = ink;
  for (const u of [-1, 1])
    for (const v of [-1, 1]) {
      const x = u * (w / 2 - 0.25),
        y = v * (h / 2 - 0.25);
      a.beginPath();
      a.arc(x, y, 0.042, 0, TAU);
      a.stroke();
    }
  const texture = new T.CanvasTexture(c);
  texture.colorSpace = T.SRGBColorSpace;
  texture.anisotropy = 4;
  return plane(
    w,
    h,
    new T.MeshBasicMaterial({ map: texture, transparent: true, depthWrite: false }),
    0.004,
  );
}

const choices = {
  clay: {
    shell: 0xf9481e,
    base: 0xae2913,
    well: 0xdb3c19,
    ink: "#8d260b",
    black: 0x20201f,
    white: 0xfff8de,
    mark: 0xff4510,
  },
  milk: {
    shell: 0xf0edde,
    base: 0xb8b3a7,
    well: 0xd9d3c3,
    ink: "#686455",
    black: 0x191a19,
    white: 0xf34a1c,
    mark: 0xffe6be,
  },
  ink: {
    shell: 0x262724,
    base: 0x191a1b,
    well: 0x181816,
    ink: "#d7d2c8",
    black: 0xff4a17,
    white: 0xfef1d8,
    mark: 0x181719,
  },
  leaf: {
    shell: 0x285e4d,
    base: 0x112922,
    well: 0x244936,
    ink: "#102a19",
    black: 0x171612,
    white: 0xfef5de,
    mark: 0xfe5527,
  },
  gold: {
    shell: 0xe6ae4b,
    base: 0x996528,
    well: 0xe9aa4d,
    ink: "#522f0e",
    black: 0x131212,
    white: 0xfef5df,
    mark: 0xff5017,
  },
};
function groupPieces(g, mat, count, order) {
  const item = new T.InstancedMesh(g, mat, count);
  item.frustumCulled = false;
  item.renderOrder = order;
  item.count = 0;
  return item;
}
// Revolve one hollow shell and batch the two finishes. The lip is open so a
// smaller piece can remain still inside it throughout a lift or landing.
function cups(colors, capacity) {
  const shape = profileMesh([
    [0, .86, 180, .35], [.86, .86, 180, .38], [.89, .82, -90, .43],
    [.89, .035, -90, .55], [.92, 0, 180, .62], [.97, 0, 180, .68],
    [1, .035, 90, .75], [1, .935, 90], [.99, .968, 62], [.96, .994, 23],
    [.93, 1, 0], [.88, 1, 0], [.86, .99, -32, .76], [.84, .99, 32, .84],
    [.82, 1, 0], [0, 1, 0],
  ]);
  const dot = profileMesh([[.028, 0, 0], [0, 0, 0]], 20);
  const band = profileMesh([[.9, 0, 0], [.82, 0, 0]]);
  const mesh = (geometry, color, count = capacity) =>
    groupPieces(geometry, material(color, .32), count, 5);
  return {
    1: mesh(shape, colors.black),
    "-1": mesh(shape, colors.white),
    dark: mesh(dot, 0x645a4a, 48),
    light: mesh(dot, 0xe9e0ca, 48),
    mark: mesh(band, colors.mark),
    shadow: contact(capacity),
  };
}

function placeCups(table, t, win) {
  const { positionFrame, previous, instances, transform } = table;
  for (const { n, x, y, z, lean, index } of gobblets(positionFrame, previous, t)) {
    const size = Math.abs(n), r = radius(size), h = height(size);
    const cup = instances[Math.sign(n)];
    const dots = (n < 0 && table.scheme !== "milk") ? instances.dark : instances.light;
    const u = x - 1.5, v = 1.5 - y;
    const shadow = r / .43;
    transform.makeScale(shadow, shadow, 1).setPosition(u + .13 * z, v - .11 * z, .007);
    instances.shadow.setMatrixAt(instances.shadow.count++, transform);
    const angle = -lean;
    const face = (dx, dz) => transform.makeRotationX(angle)
      .setPosition(u + dx, v - Math.sin(angle) * dz, z + Math.cos(angle) * dz);
    cup.setMatrixAt(cup.count++, face(0, 0).scale(new T.Vector3(r, r, h)));
    for (let i = 0; i < size; i++)
      dots.setMatrixAt(dots.count++, face((i - (size - 1) / 2) * .103, h + .003));
    const winner = positionFrame.winning?.length === 4;
    if (t >= 1 && (winner ? positionFrame.winning.includes(index) && win > 0 : table.highlighted.has(index))) {
      const k = winner ? r * (.78 + .22 * smooth(win)) : r;
      instances.mark.setMatrixAt(instances.mark.count++, face(0, h + .004).scale(new T.Vector3(k, k, 1)));
    }
  }
}

function contact(count) {
  const mat = new T.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    vertexShader: `
      varying vec2 v;
      void main(){
        gl_Position=projectionMatrix*modelViewMatrix*instanceMatrix*vec4(position,1.);
        v=position.xy;
      }`,
    fragmentShader: `
      varying vec2 v;
      void main(){
        float d=length(v);
        float a=.27*(1.-smoothstep(.38,.55,d))+.23*(1.-smoothstep(.34,.49,length(v-vec2(.082,-.08))));
        gl_FragColor=vec4(.012,.009,.006,a);
        #include <colorspace_fragment>
      }`,
  });
  return groupPieces(new T.PlaneGeometry(1.45, 1.45), mat, count, 4);
}

// A stationary base and scale hold independently turning annular trays.
// Each ring cuts its own sockets in local coordinates so the wells and
// their contents travel together, even across the last and first spokes.
function buildDial(tray, layout, colors, dark) {
  const { rows, cols, edge, radius, angle } = layout;
  const rings = [];
  const metal = material(dark ? 0xd7ae68 : 0xb28445, 0.68);
  const surface = material(colors.shell, 0.215);
  const foundation = material(colors.base, 0.17);
  const lathe = (profile, mat, group = tray) => {
    const part = new T.Mesh(profileMesh(profile, 192), mat);
    group.add(part);
    return part;
  };
  lathe(
    [
      [edge - 0.14, -0.459, 115, 0.45],
      [edge - 0.044, -0.421, 94, 0.7],
      [edge - 0.013, -0.367, 87, 0.67],
      [edge - 0.013, -0.327, 90, 0.98],
      [edge - 0.06, -0.316, 20, 0.78],
      [edge - 0.115, -0.281, 0, 0.7],
      [0, -0.281, 0, 0.45],
    ],
    foundation,
  );
  lathe(
    [
      [edge - 0.032, -0.343, 104, 0.7],
      [edge - 0.012, -0.328, 92],
      [edge - 0.012, -0.277, 84],
      [edge - 0.032, -0.26, 41],
    ],
    metal,
  );
  lathe(
    [
      [edge - 0.04, -0.29, 110, 0.75],
      [edge - 0.006, -0.26, 93, 0.95],
      [edge, -0.213, 90],
      [edge, -0.082, 90],
      [edge - 0.012, -0.041, 58],
      [edge - 0.036, -0.02, 36],
      [edge - 0.08, 0, 0],
      [edge - 0.463, 0, 0],
      [edge - 0.484, -0.01, -35],
      [edge - 0.503, -0.04, -64],
      [edge - 0.503, -0.26, -90, 0.32],
    ],
    surface,
  );
  const hub = radius(rows - 1) - 0.571;
  lathe(
    [
      [hub, -0.279, 90, 0.53],
      [hub, -0.028, 90],
      [hub - 0.025, -0.002, 29],
      [hub - 0.049, 0, 0],
      [0, 0, 0],
    ],
    surface,
  );
  const cap = hub * 0.195;
  lathe(
    [
      [cap + 0.048, 0.002, 87, 0.43],
      [cap + 0.045, 0.045, 82],
      [cap, 0.088, 36],
      [cap - 0.018, 0.091, 14],
      [cap * 0.69, 0.091, 0],
      [cap * 0.55, 0.068, -40],
      [0, 0.068, 0],
    ],
    metal,
  );
  lathe(
    [
      [cap * 0.53, 0.068, 89, 0.54],
      [cap * 0.48, 0.099, 65],
      [cap * 0.26, 0.125, 31],
      [0, 0.131, 0],
    ],
    foundation,
  );
  const well = profileMesh(socket, 72);
  for (let row = 0; row < rows; row++) {
    const r = radius(row),
      o = r + 0.539,
      i = r - 0.539;
    const ring = new T.Group();
    rings.push(ring);
    tray.add(ring);
    const top = material(colors.shell, 0.19, 0.483, r, angle);
    top.defines.RADIAL = 1;
    lathe(
      [
        [o, -0.26, 90, 0.25],
        [o, -0.029, 87, 0.49],
        [o - 0.008, -0.009, 53, 0.81],
        [o - 0.029, 0, 0],
        [i + 0.029, 0, 0],
        [i + 0.008, -0.009, -53, 0.81],
        [i, -0.029, -87, 0.49],
        [i, -0.26, -90, 0.25],
      ],
      top,
      ring,
    );
    const h = groupPieces(well, material(colors.well, 0.19), cols, 2);
    const matrix = new T.Matrix4();
    for (let col = 0; col < cols; col++) {
      const { x, y } = layout.at(row, col);
      h.setMatrixAt(h.count++, matrix.makeTranslation(x, y, -0.0002));
    }
    ring.add(h);
    // A brass track inset runs between consecutive sockets.
    const wire = lathe(
      [
        [r + 0.012, 0.001, 26],
        [r, 0.005, 0],
        [r - 0.012, 0.001, -26],
      ],
      metal,
      ring,
    );
    const wireMat = material(dark ? 0xc1a366 : 0x755732, 0.41, 0.489, r, angle);
    wireMat.defines.RADIAL = 1;
    wire.material = wireMat;
  }
  const artwork = document.createElement("canvas");
  artwork.width = artwork.height = 2048;
  drawDial(artwork, layout, dark ? "#efd19a" : colors.ink, dark ? "#947853" : "#ecd098");
  const map = new T.CanvasTexture(artwork);
  map.colorSpace = T.SRGBColorSpace;
  map.anisotropy = 4;
  const dial = plane(
    edge * 2,
    edge * 2,
    new T.MeshBasicMaterial({ map, transparent: true, depthWrite: false }),
    0.006,
  );
  dial.renderOrder = 3;
  tray.add(dial);
  return rings;
}

function dialPointer(layout, dark, won) {
  const texture = document.createElement("canvas");
  const width = layout.edge;
  texture.width = 1024;
  texture.height = Math.ceil((texture.width * 0.6) / width);
  const ctx = texture.getContext("2d");
  ctx.translate(0, texture.height / 2);
  ctx.scale(texture.width / width, texture.width / width);
  pointerArt(ctx, layout, dark, won);
  const map = new T.CanvasTexture(texture);
  map.colorSpace = T.SRGBColorSpace;
  const g = new T.PlaneGeometry(width, (width * texture.height) / texture.width);
  g.translate(width / 2, 0, 0.026);
  return groupPieces(
    g,
    new T.MeshBasicMaterial({ map, transparent: true, depthWrite: false }),
    won ? layout.cols : 1,
    8,
  );
}

function release(group) {
  const geometries = new Set(),
    materials = new Set();
  group.traverse((obj) => {
    if (obj.geometry) geometries.add(obj.geometry);
    if (obj.material) materials.add(obj.material);
    if (obj.isInstancedMesh) obj.dispose();
  });
  for (const g of geometries) g.dispose();
  for (const m of materials) {
    m.map?.dispose();
    m.dispose();
  }
  group.clear();
}

// The far edge should look slightly shorter at an angle. Fit the projected
// tray to the replay area, which can be off-centre in the WebGL canvas.
export class TableProjection {
  overhead = new T.OrthographicCamera(-1, 1, 1, -1);
  oblique = new T.PerspectiveCamera(16, 1);
  rotation = new T.Matrix4();
  inverse = new T.Matrix4();

  fit({ w, h, kind, dial, view }, full, area) {
    const { angle, tilt } = view;
    // At four board lengths the far edge is about 12% narrower at the
    // default tilt. Pull back as we approach the exact overhead view.
    const flat = tilt < rad(0.5);
    const distance = (4 * Math.max(w, h)) / (flat ? 1 : Math.min(1, tilt / rad(20)));
    const cam = flat ? this.overhead : this.oblique;
    cam.near = distance * 0.5;
    cam.far = distance * 1.5;
    cam.position.set(0, -Math.sin(tilt) * distance, Math.cos(tilt) * distance);
    cam.lookAt(0, 0, 0);
    cam.updateMatrixWorld();
    cam.clearViewOffset();
    this.rotation.makeRotationZ(angle);
    this.inverse.makeRotationZ(-angle);

    // Bound the underside, rim and outer counters in a square viewport.
    // A circular tray has the same silhouette at every rotation.
    const p = new T.Vector3();
    let left = Infinity,
      right = -Infinity,
      bottom = Infinity,
      top = -Infinity;
    const include = (x, y, z) => {
      p.set(x, y, z);
      if (!dial) p.applyMatrix4(this.rotation);
      p.project(cam);
      left = Math.min(left, p.x);
      right = Math.max(right, p.x);
      bottom = Math.min(bottom, p.y);
      top = Math.max(top, p.y);
    };
    for (const x of [-1, 1])
      for (const y of [-1, 1]) {
        include(x * w / 2, y * h / 2, -0.46);
        include(x * w / 2, y * h / 2, 0);
        include(x * (w / 2 - 0.44), y * (h / 2 - 0.44), counterTop(kind));
      }
    const scale = Math.min(area.width / (right - left), area.height / (top - bottom));
    const ox = area.x - full.x + (area.width - (left + right) * scale) / 2;
    const oy = area.y - full.y + (area.height + (top + bottom) * scale) / 2;
    // Crop and translate the same square viewport, preserving a single pixel scale.
    cam.setViewOffset(2 * scale, 2 * scale, scale - ox, scale - oy, full.width, full.height);
    this.camera = cam;
    this.width = full.width;
    this.height = full.height;
    return cam;
  }

  project(x, y, z) {
    const p = new T.Vector3(x, y, z).applyMatrix4(this.rotation);
    // One row of depth at this particular distance from the lens.
    const near = new T.Vector3(p.x, p.y - 0.5, z).project(this.camera);
    const far = new T.Vector3(p.x, p.y + 0.5, z).project(this.camera);
    p.project(this.camera);
    return {
      x: (1 + p.x) * this.width / 2,
      y: (1 - p.y) * this.height / 2,
      spacing: (far.y - near.y) * this.height / 2,
    };
  }

  // Intersect the pointer ray with the plane of the counter faces.
  unproject(x, y, z) {
    const ray = new T.Vector3(2 * x / this.width - 1, 1 - 2 * y / this.height, -1);
    const end = ray.clone().setZ(1).unproject(this.camera);
    ray.unproject(this.camera);
    return ray.lerp(end, (z - ray.z) / (end.z - ray.z)).applyMatrix4(this.inverse);
  }
}

export class Table {
  constructor(canvas, area, onReset, onLost) {
    this.canvas = canvas;
    this.area = area;
    this.renderer = new T.WebGLRenderer({
      canvas,
      alpha: true,
      antialias: true,
      powerPreference: "low-power",
    });
    this.renderer.setClearColor(0, 0);
    this.scene = new T.Scene();
    this.projection = new TableProjection();
    this.tray = new T.Group();
    this.scene.add(this.tray);
    this.transform = new T.Matrix4();
    this.defaultView = { angle: rad(-8), tilt: rad(31) };
    this.view = { ...this.defaultView };
    this.frame = 0;
    this.preferred = null;
    this.resize = new ResizeObserver(() => this.invalidate());
    this.resize.observe(canvas);
    this.resize.observe(area);
    canvas.addEventListener("webglcontextlost", (event) => {
      event.preventDefault();
      onLost?.();
    });
    const release = (e) => {
      if (!this.down || this.down.id !== e.pointerId) return;
      this.down = null;
      area.classList.remove("grabbing");
    };
    area.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || !e.isPrimary || !this.key || canvas.hidden) return;
      if (e.target.closest("button,a,input,select")) return;
      this.tween = null;
      this.down = { id: e.pointerId, x: e.clientX, y: e.clientY, ...this.view };
      area.setPointerCapture(e.pointerId);
      area.classList.add("grabbing");
    });
    area.addEventListener("pointermove", (e) => {
      const from = this.down;
      if (!from || e.pointerId !== from.id) return;
      const dx = e.clientX - from.x,
        dy = e.clientY - from.y;
      if (!from.moved && Math.hypot(dx, dy) <= 5) return;
      if (!from.moved) onReset?.();
      from.moved = true;
      this.view = { angle: from.angle + dx * 0.009, tilt: clamp(from.tilt - dy * 0.006, 0, rad(61)) };
      this.invalidate();
    });
    for (const ev of ["pointerup", "pointercancel", "lostpointercapture"])
      area.addEventListener(ev, release);
    area.addEventListener("dblclick", () => {
      this.cameraView(false);
      onReset?.();
    });
  }
  pieceAt(clientX, clientY) {
    if (!this.projection.camera || this.tween) return null;
    const bounds = this.canvas.getBoundingClientRect();
    const z = counterTop(this.kind);
    const { x: u, y: v } = this.projection.unproject(clientX - bounds.x, clientY - bounds.y, z);
    const slot = this.dial
      ? this.dial.cell(u, v)
      : {
          col: Math.round(u + (this.cols - 1) / 2),
          row: Math.round((this.rows - 1) / 2 - v),
        };
    if (!slot) return null;
    const { row, col } = slot;
    if (Math.abs(this.board[row]?.[col]) !== 1) return null;
    if (this.landing !== null && (this.changed.has(row * this.cols + col) || row === this.spin?.ring))
      return null;
    const { x, y } = this.position(row, col);
    if (Math.hypot(x - u, y - v) > 0.44) return null;
    const point = this.projection.project(x, y, z);
    return { col, row, diameter: point.spacing * 0.66, x: point.x, y: point.y };
  }
  position(row, col) {
    if (this.dial) return this.dial.at(row, col - (row === this.spin?.ring ? this.offset : 0));
    return { x: col - (this.cols - 1) / 2, y: (this.rows - 1) / 2 - row };
  }
  cameraView(flat) {
    const target = flat ? { angle: 0, tilt: 0 } : { ...this.defaultView };
    const delta = this.view.angle - target.angle;
    target.angle += Math.round(delta / TAU) * TAU;
    this.tween =
      target.angle === this.view.angle && target.tilt === this.view.tilt
        ? null
        : { from: this.view, to: target, start: performance.now() };
    this.invalidate();
  }
  set(frame, previous, game, animate = false, style = null, stretch = 1) {
    if (!frame?.board?.length) return;
    const rows = frame.board.length,
      cols = frame.board[0].length;
    this.dial = ringBoard(frame);
    const kind = this.dial ? "rings" : game === "go9x9" ? "go" : (game === "othello" || game === "gobblet") ? "grid" : "holes";
    const scheme = style || defaultFinish(game, frame);
    const id = [cols, rows, kind, scheme, game].join(".");
    if (this.key !== id) {
      this.key = id;
      this.cols = cols;
      this.rows = rows;
      this.kind = kind;
      this.scheme = scheme;
      this.game = game;
      this.build();
    }
    const last = previous?.board;
    const ring = frame.rotation?.ring;
    this.spin =
      this.dial && last && ring >= 0 && ring < rows && ringSteps(frame, ring) ? frame.rotation : null;
    this.offset = 0;
    this.positionFrame = frame;
    this.previous = previous;
    this.motion = transition(previous, frame, game);
    this.changed = this.motion.changed;
    const mark =
      game === "othello" && last
        ? [...this.changed].filter((i) => !last[Math.floor(i / cols)][i % cols])
        : [...this.motion.mark];
    this.board = frame.board;
    this.winning =
      frame.winning?.length >= 3 && (game === "connect4" || game === "tictactoe") ? frame.winning : null;
    this.pattern = winningPattern(game, frame);
    this.dialSignal = this.dial && dialMarks(frame, this.dial, this.pattern);
    this.highlighted = new Set(this.winning || mark.slice(-1));
    this.stretch = stretch;
    this.landing = animate && (this.changed.size || this.motion.exits.size || this.spin) && !reduced() ? performance.now() : null;
    this.flips = new Map();
    if (game === "othello" && mark.length === 1 && this.landing !== null) {
      // Each captured disc turns over the axis perpendicular to its capture ray.
      const source = mark[0];
      for (const index of this.changed) {
        if (index === source) continue;
        const x = (index % cols) - (source % cols);
        const y = Math.floor(source / cols) - Math.floor(index / cols);
        const axis = new T.Vector3(-y, x, 0).normalize();
        this.flips.set(index, { axis, delay: 0.2 + 0.03 * Math.max(Math.abs(x), Math.abs(y)) });
      }
    }
    if (this.landing === null) this.place(1, 1);
    this.invalidate();
  }
  build() {
    const { cols, rows, kind, tray, scheme } = this;
    release(tray);
    const round = kind === "holes";
    const w = this.dial ? this.dial.edge * 2 : cols + 0.77,
      h = this.dial ? w : rows + 0.77,
      r = this.dial ? w / 2 : 0.4;
    this.w = w;
    this.h = h;
    const colors =
      this.dial && scheme === "ink"
        ? { ...choices.ink, shell: 0x20394b, base: 0x101923, well: 0x102234 }
        : choices[scheme];
    const sides = cols * rows >= 145 ? 36 : 68;
    this.shadow = shadow(w, h, r);
    tray.add(this.shadow);
    this.rings = null;
    if (this.dial) {
      this.rings = buildDial(tray, this.dial, colors, scheme === "ink" || scheme === "leaf");
    } else {
      tray.add(
        new T.Mesh(
          caseGeometry(w - 0.086, h - 0.086, r - 0.02, -0.31, 0.148, 0.025),
          material(colors.base, 0.072),
        ),
      );
      tray.add(
        new T.Mesh(
          caseGeometry(w, h, r, 0, 0.323, 0.082, false),
          material(colors.shell, 0.148, round ? 0.483 : 0, cols, rows, kind === "go" ? 1 : 0),
        ),
      );
      const matrix = this.transform;
      if (round) {
        const holes = groupPieces(profileMesh(socket, sides), material(colors.well, 0.19), cols * rows, 2);
        for (let y = 0; y < rows; y++)
          for (let x = 0; x < cols; x++) {
            holes.setMatrixAt(
              holes.count++,
              matrix.makeTranslation(x - (cols - 1) / 2, (rows - 1) / 2 - y, -0.0002),
            );
          }
        tray.add(holes);
      }
      const print = stamps(w, h, cols, rows, kind, colors.ink, this.game);
      print.renderOrder = 3;
      tray.add(print);
    }
    this.trace = plane(1, 0.05, new T.MeshBasicMaterial({ color: colors.mark }), 0.17);
    tray.add(this.trace);
    if (this.game === "gobblet") {
      this.instances = cups(colors, cols * rows + 1);
      tray.add(...Object.values(this.instances));
      return;
    }
    const g = profileMesh(kind === "go" ? pebble : kind === "grid" ? reversible : disc, sides);
    const counter = (tone, reverse, gloss) => {
      const mat = material(tone, gloss);
      if (kind === "grid") {
        mat.defines.REVERSIBLE = 1;
        mat.uniforms.reverseTone = { value: new T.Color(reverse) };
      }
      return mat;
    };
    const size = cols * rows;
    // A chain can leave a transient stone outside a fully occupied tray.
    const capacity = size + Math.min(size, 2 * (cols + rows));
    const socketShadow = contact(size);
    const spot = profileMesh(
      [
        [0.076, 0, 0],
        [0.071, 0.005, 0],
        [0, 0.006, 0],
      ],
      40,
    );
    this.instances = {
      1: groupPieces(g, counter(colors.black, colors.white, 0.39), capacity, 5),
      "-1": groupPieces(g, counter(colors.white, colors.black, 0.3), capacity, 5),
      2: groupPieces(
        profileMesh(
          [
            [0.368, -0.17, 90, 0.5],
            [0.368, 0.04, 90],
            [0.305, 0.098, 35],
            [0, 0.098, 0],
          ],
          sides,
        ),
        material(0x858272, 0.27),
        size,
        5,
      ),
      3: groupPieces(
        profileMesh(
          [
            [0.435, -0.13, 90],
            [0.435, -0.012, 19],
            [0, -0.01, 0],
          ],
          sides,
        ),
        material(colors.base, 0.01),
        size,
        5,
      ),
      mark: groupPieces(spot, material(colors.mark, 0.35), size, 6),
      shadow: socketShadow,
    };
    if (this.game === "designed") {
      // An inset ring follows the groove on the face of each counter. The
      // central dot still distinguishes the move that completed the pattern.
      const ring = profileMesh(
        [
          [0.295, 0, 25],
          [0.288, 0.005, 0],
          [0.247, 0.005, 0],
          [0.24, 0, -25],
        ],
        sides,
      );
      this.instances.ring = groupPieces(ring, material(colors.mark, 0.35), size, 6);
    }
    if (this.dial) {
      const dark = scheme === "ink" || scheme === "leaf";
      this.instances.hand = dialPointer(this.dial, dark, false);
      this.instances.rays = dialPointer(this.dial, dark, true);
    }
    tray.add(...Object.values(this.instances));
  }
  // Trace only lines reported by the game. A skipped move or a seek draws
  // the complete line immediately, independently of the search overlay.
  finishLine(progress) {
    const { trace, winning, cols, rows } = this;
    trace.visible = !!winning && progress > 0;
    if (!trace.visible) return;
    const a = winning[0],
      b = winning.at(-1);
    const dx = (b % cols) - (a % cols),
      dy = Math.floor(a / cols) - Math.floor(b / cols);
    const t = 1 - (1 - progress) ** 3;
    trace.position.x = (a % cols) - (cols - 1) / 2 + (dx * t) / 2;
    trace.position.y = (rows - 1) / 2 - Math.floor(a / cols) + (dy * t) / 2;
    trace.rotation.z = Math.atan2(dy, dx);
    trace.scale.x = Math.hypot(dx, dy) * t;
  }
  place(t, win) {
    this.finishLine(win);
    if (this.rings) {
      this.offset = this.spin ? this.spin.steps * (1 - smooth(clamp((t - 0.34) / 0.66, 0, 1))) : 0;
      this.rings.forEach((g, row) => {
        g.rotation.z = this.spin?.ring === row ? this.offset * this.dial.angle : 0;
      });
    }
    for (const obj of Object.values(this.instances)) obj.count = 0;
    const { cols, rows, kind, transform, instances } = this;
    if (this.game === "gobblet") {
      placeCups(this, t, win);
      for (const obj of Object.values(instances)) obj.instanceMatrix.needsUpdate = true;
      return;
    }
    const travel = slideProgress(t);
    const place = (piece, x, y, z) => piece.setMatrixAt(piece.count++, transform.makeTranslation(x, y, z));
    for (let i = 0; i < rows * cols; i++) {
      const col = i % cols,
        row = Math.floor(i / cols),
        n = this.board[row][col],
        piece = instances[stoneColor(this.positionFrame, n)];
      if (!piece) continue;
      let { x, y } = this.position(row, col);
      let z = kind === "grid" ? 0.168 : 0;
      const moving = t < 1 && this.changed.has(i);
      if (kind !== "holes" && !this.dial && n === 2) z += 0.18;
      const flip = moving && this.flips.get(i);
      if (flip) {
        const angle = Math.PI * (1 - smooth(clamp((t - flip.delay) / 0.6, 0, 1)));
        z += 0.33 * Math.sin(angle);
        transform.makeRotationAxis(flip.axis, angle).setPosition(x, y, z);
        piece.setMatrixAt(piece.count++, transform);
      } else {
        const slide = moving && this.motion?.slides.get(i);
        if (slide) {
          x -= slide.dx * (1 - travel);
          y += slide.dy * (1 - travel);
          z += 0.26 * Math.sin(Math.PI * travel);
        } else if (moving && this.motion?.drop === i && !this.labels) {
          // Follow the column to the lowest open cell, then settle into its well.
          const slide = smooth(Math.min(1, t / 0.78));
          const sink = Math.max(0, (t - 0.73) / 0.27);
          y += (row || 1) * (1 - slide);
          z += 0.42 - 0.16 * slide - 0.26 * sink * sink;
        } else if (moving) {
          const quick = this.spin || this.motion?.slides.size || this.motion?.exits.size;
          const fall = quick ? Math.min(1, t / 0.34) : kind === "grid" ? Math.min(1, t / 0.4) : t;
          z += 0.56 * (1 - fall * fall);
        }
        place(piece, x, y, z);
      }
      if (n !== 3) place(instances.shadow, x, y, 0.007);
      if (this.highlighted.has(i) && (win > 0 || this.changed.has(i)))
        place(instances.mark, x, y, z + (kind === "go" ? 0.375 : 0.169));
    }
    if (t < 1 && this.motion?.exits.size) {
      for (const [id, { dx, dy, stone }] of this.motion.exits) {
        const piece = instances[stoneColor(this.positionFrame, stone)];
        const { x, y } = this.position(Math.floor(id / cols), id % cols);
        const fall = Math.max(0, (travel - 0.55) / 0.45);
        const scale = 1 - fall * fall;
        const z = 0.32 * Math.sin(Math.PI * travel) - fall * fall;
        transform.makeScale(scale, scale, scale).setPosition(x + dx * travel, y - dy * travel, z);
        piece.setMatrixAt(piece.count++, transform);
      }
    }
    if (this.dialSignal) {
      const { hand, wins } = this.dialSignal;
      const arm = (mesh, col, scale) => {
        const m = transform.makeRotationZ(Math.PI / 2 - col * this.dial.angle);
        m.elements[0] *= scale;
        m.elements[1] *= scale;
        mesh.setMatrixAt(mesh.count++, m);
      };
      if (hand !== null && (!wins.length || win < 1)) {
        instances.hand.material.opacity = smooth(clamp(t / 0.26, 0, 1)) * (wins.length ? 1 - win : 1);
        arm(instances.hand, hand - this.offset, 1);
      }
      if (win > 0 && wins.length) {
        instances.rays.material.opacity = clamp(win * 2, 0, 1);
        for (const col of wins) arm(instances.rays, col, 1 - 0.75 * (1 - win) ** 3);
      }
    }
    if (this.pattern && win > 0) {
      const scale = 1 - 0.7 * (1 - win) ** 3;
      for (const index of this.pattern) {
        const col = index % cols,
          row = Math.floor(index / cols),
          cell = this.board[row][col];
        const z = cell === 0 ? 0.003 : cell === 2 ? 0.1 : 0.169;
        const { x, y } = this.position(row, col);
        transform.makeScale(scale, scale, 1).setPosition(x, y, z);
        instances.ring.setMatrixAt(instances.ring.count++, transform);
      }
    }
    for (const obj of Object.values(instances)) obj.instanceMatrix.needsUpdate = true;
  }
  invalidate() {
    if (!this.frame) this.frame = requestAnimationFrame((now) => this.draw(now));
  }
  draw(now) {
    this.frame = 0;
    if (!this.key || this.canvas.hidden) return;
    const full = this.canvas.getBoundingClientRect(),
      area = this.area.getBoundingClientRect();
    if (!full.width || !area.width || area.height < 1) return;
    const renderer = this.renderer;
    const scale = Math.min(
      2,
      Math.max(1.25, devicePixelRatio),
      Math.sqrt(2350000 / (full.width * full.height)),
    );
    const ww = Math.round(full.width * scale),
      hh = Math.round(full.height * scale);
    if (this.canvas.width !== ww || this.canvas.height !== hh) renderer.setSize(ww, hh, false);
    if (this.tween) {
      const m = this.tween,
        f = reduced() ? 1 : clamp((now - m.start) / 495, 0, 1);
      const mix = (k) => m.to[k] + (m.from[k] - m.to[k]) * (1 - f) ** 4;
      this.view = { angle: mix("angle"), tilt: mix("tilt") };
      if (f >= 1) this.tween = null;
      else this.invalidate();
    }
    if (this.landing !== null) {
      const elapsed = reduced() ? Infinity : (now - this.landing) / this.stretch;
      const duration = this.game === "gobblet" ? gobbletDuration : this.motion.slides.size || this.motion.exits.size
        ? slideDuration
        : this.spin ? 352 : this.flips.size ? 344 : this.motion.drop != null ? 306 : 246;
      const t = clamp(elapsed / duration, 0, 1);
      const win = this.winning || this.pattern || (this.game === "gobblet" && this.positionFrame.winning?.length) ? clamp((elapsed - duration) / 212, 0, 1) : 1;
      this.place(t, win);
      if (t >= 1 && win >= 1) this.landing = null;
      else this.invalidate();
    }
    const { angle } = this.view;
    const cam = this.projection.fit(this, full, area);
    this.tray.rotation.z = angle;
    this.shadow.material.uniforms.direction.value.set(0.31, -0.23).rotateAround(new T.Vector2(), -angle);
    renderer.render(this.scene, cam);
    // Keep HTML search labels pinned to their cells through turns, zoom and resize.
    if (this.labels?.length) {
      const points = this.labels.map(({ row, col, played }) => {
        const center = this.position(row, col);
        return this.projection.project(center.x, center.y, played ? counterTop(this.kind) : 0.03);
      });
      // Use one size even when the played counter projects toward a neighbouring badge.
      let diameter = 51;
      const played = points[this.labels.findIndex((pin) => pin.played)];
      for (const point of points) {
        diameter = Math.min(diameter, point.spacing * 0.79);
        if (played && point !== played)
          diameter = Math.min(diameter, 0.92 * Math.hypot(point.x - played.x, point.y - played.y));
      }
      this.labels.forEach(({ badge }, i) => {
        const { x, y } = points[i];
        badge.style.transform = `translate(${x}px,${y}px) translate(-50%,-50%)`;
        badge.style.setProperty("--size", diameter + "px");
      });
    }
  }
  destroy() {
    cancelAnimationFrame(this.frame);
    this.resize.disconnect();
    release(this.tray);
    this.renderer.dispose();
  }
}
