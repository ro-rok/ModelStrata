// The homepage's core of bricks, for any number of layers of the open table. Drawn with three.js when there is a graphics card,
// and as a Canvas 2D projection of the same bricks when there is not.
import { mix, rgb, type Rgb } from '../../site/cells';
import { clamp, hasGraphicsCard } from '../../site/core';
import { onResize } from '../../site/onResize';
import { bricksOf, rings, shownColumns, SLOTS, type Brick, type TableLayer } from './table';

const TAU = Math.PI * 2;
const R = 19;
const TALL = 1.3;
const STANDING = 50;
const SEAM = 1.8;
const PULL = 13;
const FALL = 24;
const ease = (t: number) => 1 - (1 - t) ** 3;

/** Yellow is a training row and blue a test row, as everywhere in this design. Only what a step changed is bright. */
const TONES: Record<Brick['part'], { rest: [Rgb, Rgb]; hot: [Rgb, Rgb] }> = {
  file: { rest: [[74, 74, 64], [243, 242, 230]], hot: [[74, 74, 64], [243, 242, 230]] },
  all: { rest: [[52, 52, 43], [134, 134, 112]], hot: [[186, 189, 44], [244, 248, 74]] },
  train: { rest: [[50, 51, 33], [116, 118, 48]], hot: [[190, 193, 44], [244, 248, 74]] },
  test: { rest: [[34, 46, 58], [70, 102, 132]], hot: [[94, 148, 200], [172, 212, 252]] },
  new: { rest: [[232, 236, 96], [255, 255, 214]], hot: [[232, 236, 96], [255, 255, 214]] },
};
const tone = (b: Brick) => mix(...TONES[b.part][b.changed ? 'hot' : 'rest'], b.level);
const out = (b: Brick) => (b.changed || b.part === 'new' ? 0.9 + b.level * 0.5 : -0.5 + b.level * 0.9);

export interface StackState {
  /** Layers standing: 2.4 is two whole layers and four tenths of the third. */
  p: number;
  turn: number;
  /** How far each layer is drawn out, 0 to 1. */
  pull: number[];
}
export interface Hit {
  layer: number;
  row: number;
  column: number;
}
interface Drawn {
  bricks: (Brick & { theta: number; at: number })[];
  width: number;
  /** Height of one ring. */
  ring: number;
  height: number;
}
interface Renderer {
  resize(w: number, h: number): void;
  render(): void;
  dispose(): void;
}
export type Stack = NonNullable<Awaited<ReturnType<typeof createStack>>>;

const drawn = (layer: TableLayer, ring: number): Drawn => {
  const C = shownColumns(layer).length || 1;
  const total = rings(layer);
  return {
    width: ((TAU * R) / C / SLOTS) * 0.92,
    ring,
    height: total * ring,
    bricks: bricksOf(layer).map((b) => ({
      ...b,
      theta: ((b.column + ((b.slot + 0.5) / SLOTS) * 0.95 + 0.025) / C) * TAU,
      at: (b.ring / total) * 0.6 + (((b.slot * 7919 + b.column * 104729 + b.ring * 31) % 97) / 97) * 0.16,
    })),
  };
};

/** Where every layer sits for the layers standing so far, and how much the picture has to show. */
function sit(layers: Drawn[], p: number) {
  let y = 0;
  const at = layers.map((l, k) => {
    const f = clamp(p - k);
    const base = y;
    y += (l.height + SEAM) * ease(clamp(f * 1.3));
    return { f, y: base };
  });
  return { at, top: Math.max(8, y - SEAM) };
}
const TILT = 0.24;
const frame = (top: number, wide: boolean) => ({ units: Math.max(wide ? 54 : 60, top * 1.0 + 20), look: top / 2 });

export async function createStack(host: HTMLElement, tables: TableLayer[], signal: AbortSignal) {
  // Many layers are pressed flatter, as on the homepage, so the whole stack stays in the picture.
  const ring = clamp(STANDING / tables.reduce((n, t) => n + rings(t), 0), 0.5, TALL);
  const layers = tables.map((t) => drawn(t, ring));
  const state: StackState = { p: 0, turn: 0, pull: layers.map(() => 0) };
  // The view follows the height of the stack, a little behind it.
  const view = frame(8, true);
  let canvas = document.createElement('canvas');
  let r: Renderer | null = null;
  if (hasGraphicsCard()) {
    try {
      r = await withThree(canvas, layers, state, view);
    } catch {
      canvas = document.createElement('canvas'); // a canvas keeps its first context, so the fallback needs a new one
    }
  }
  const how = r ? 'webgl' : '2d';
  const renderer = r ?? flat(canvas, layers, state, view);
  if (signal.aborted) {
    renderer.dispose();
    return null;
  }
  host.dataset.renderer = how;
  canvas.setAttribute('aria-hidden', 'true');
  host.prepend(canvas);
  let W = 1;
  let H = 1;
  const follow = (share: number) => {
    const want = frame(sit(layers, state.p).top, W > 520);
    view.units += (want.units - view.units) * share;
    view.look += (want.look - view.look) * share;
  };
  const resize = () => {
    [W, H] = [Math.max(1, host.clientWidth), Math.max(1, host.clientHeight)];
    renderer.resize(W, H);
    renderer.render();
  };
  resize();
  const stop = onResize(host, resize);
  return {
    state,
    /** Draws once. `share` is how much of the way the view moves towards the stack. */
    render(share: number) {
      follow(share);
      renderer.render();
    },
    /** The cell under a point of the page, found on the cylinder itself. */
    hit(clientX: number, clientY: number): Hit | null {
      const box = canvas.getBoundingClientRect();
      const u = H / view.units;
      const wx = (clientX - box.left - W / 2) / u;
      const { at } = sit(layers, state.p);
      for (let k = layers.length - 1; k >= 0; k--) {
        const x = wx - state.pull[k] * PULL;
        if (at[k].f < 0.999 || Math.abs(x) > R) continue;
        const z = Math.sqrt(R * R - x * x);
        const y = ((H / 2 - (clientY - box.top)) / u + z * Math.sin(TILT)) / Math.cos(TILT) + view.look - at[k].y;
        if (y < 0 || y >= layers[k].height) continue;
        const C = shownColumns(tables[k]).length;
        const q = ((((Math.atan2(x, z) - state.turn) % TAU) + TAU) % TAU) * (C / TAU);
        const column = Math.floor(q);
        const row = Math.floor(y / ring) * SLOTS + Math.floor(clamp((q - column - 0.025) / 0.95, 0, 0.999) * SLOTS);
        return row < tables[k].rows.length ? { layer: k, row, column } : null;
      }
      return null;
    },
    dispose() {
      stop();
      renderer.dispose();
      canvas.remove();
    },
  };
}

async function withThree(canvas: HTMLCanvasElement, layers: Drawn[], s: StackState, view: { units: number; look: number }): Promise<Renderer> {
  const T = await import('three');
  const renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;
  const scene = new T.Scene();
  // A long lens, so the point under the pointer can be worked out without perspective.
  const cam = new T.PerspectiveCamera(9, 1, 1, 4000);
  const spin = new T.Group();
  const key = new T.DirectionalLight(0xffffff, 3.3);
  const fill = new T.DirectionalLight(0xd9dccb, 0.6);
  const sky = new T.HemisphereLight(0xf4f4e6, 0x14140e, 0.75);
  const small = matchMedia('(max-width: 860px)').matches;
  key.castShadow = true;
  key.shadow.mapSize.setScalar(small ? 1024 : 2048);
  key.shadow.bias = -0.0012;
  key.shadow.normalBias = 0.06;
  scene.add(spin, key, key.target, fill, fill.target, sky);
  const box = new T.BoxGeometry(1, 1, 1);
  box.translate(0, 0, -0.5);
  const drum = new T.CylinderGeometry(R - 2.4, R - 2.4, 1, 72);
  const brick = new T.MeshStandardMaterial({ roughness: 0.78, metalness: 0.02 });
  const inside = new T.MeshStandardMaterial({ color: 0x0c0c0a, roughness: 1 });
  const o = new T.Object3D();
  const colour = new T.Color();
  const groups = layers.map((l) => {
    const g = new T.Group();
    const m = new T.InstancedMesh(box, brick, Math.max(1, l.bricks.length));
    m.castShadow = m.receiveShadow = true;
    m.frustumCulled = false;
    m.instanceMatrix.setUsage(T.DynamicDrawUsage);
    l.bricks.forEach((b, i) => {
      const [red, green, blue] = tone(b);
      m.setColorAt(i, colour.setRGB(red / 255, green / 255, blue / 255, T.SRGBColorSpace));
    });
    const plug = new T.Mesh(drum, inside);
    plug.receiveShadow = true;
    g.add(m, plug);
    spin.add(g);
    return { g, m, plug, f: -1 };
  });
  const place = (k: number, f: number) => {
    const [G, l] = [groups[k], layers[k]];
    if (Math.abs(G.f - f) < 1e-5) return;
    G.f = f;
    l.bricks.forEach((b, i) => {
      const t = clamp((f - b.at) / 0.24);
      const e = ease(t);
      const r = R + out(b) + (1 - e) * 5;
      const grow = clamp(t * 5);
      o.position.set(Math.sin(b.theta) * r, (b.ring + 0.5) * l.ring + (1 - e) * (FALL + (b.slot % 4) * 3), Math.cos(b.theta) * r);
      o.rotation.set((1 - e) * (1.3 + (b.slot % 3)), b.theta, (1 - e) * 1.1);
      o.scale.set(l.width * grow, l.ring * 0.86 * grow, 3.4 * grow);
      o.updateMatrix();
      G.m.setMatrixAt(i, o.matrix);
    });
    G.m.instanceMatrix.needsUpdate = true;
    const level = clamp((f - 0.02) / 0.8) * l.height;
    G.plug.scale.y = Math.max(0.01, level);
    G.plug.position.y = level / 2;
  };
  let [W, H] = [1, 1];
  return {
    resize(w, h) {
      [W, H] = [w, h];
      renderer.setPixelRatio(Math.min(small ? 1.75 : 2, devicePixelRatio || 1));
      renderer.setSize(w, h, false);
    },
    render() {
      const { at } = sit(layers, s.p);
      groups.forEach((G, k) => {
        G.g.visible = at[k].f > 0.001;
        if (!G.g.visible) return;
        // Drawn out sideways on the screen, whichever way the stack is turned.
        G.g.position.set(Math.cos(s.turn) * s.pull[k] * PULL, at[k].y, Math.sin(s.turn) * s.pull[k] * PULL);
        place(k, at[k].f);
      });
      spin.rotation.y = s.turn;
      const dist = view.units / 2 / Math.tan((cam.fov * Math.PI) / 360);
      cam.aspect = W / H;
      cam.position.set(0, view.look + Math.sin(TILT) * dist, Math.cos(TILT) * dist);
      cam.lookAt(0, view.look, 0);
      cam.updateProjectionMatrix();
      key.position.set(-62, view.look + 66, 74);
      key.target.position.set(0, view.look, 0);
      const reach = Math.max(48, view.units * 0.75);
      Object.assign(key.shadow.camera, { left: -reach, right: reach, top: reach, bottom: -reach, near: 1, far: 400 });
      key.shadow.camera.updateProjectionMatrix();
      fill.position.set(80, view.look - 10, 40);
      fill.target.position.set(0, view.look, 0);
      renderer.render(scene, cam);
    },
    dispose() {
      groups.forEach((G) => G.m.dispose());
      [box, drum, brick, inside].forEach((x) => x.dispose());
      renderer.dispose();
      renderer.forceContextLoss();
    },
  };
}

/** The same bricks without a graphics card: only the half that faces the reader. */
function flat(canvas: HTMLCanvasElement, layers: Drawn[], s: StackState, view: { units: number; look: number }): Renderer {
  const x = canvas.getContext('2d')!;
  const tones = layers.map((l) => l.bricks.map(tone));
  const [sin, cos] = [Math.sin(TILT), Math.cos(TILT)];
  let [W, H] = [1, 1];
  return {
    resize(w, h) {
      [W, H] = [w, h];
      const dpr = Math.min(2, devicePixelRatio || 1);
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      x.setTransform(dpr, 0, 0, dpr, 0, 0);
    },
    render() {
      const u = H / view.units;
      const Y = (y: number, z: number) => H / 2 - ((y - view.look) * cos - z * sin) * u;
      const disc = (cx: number, y: number, r: number, fill: string) => {
        x.beginPath();
        x.ellipse(cx, Y(y, 0), r * u, r * u * sin, 0, 0, TAU);
        x.fillStyle = fill;
        x.fill();
      };
      x.clearRect(0, 0, W, H);
      sit(layers, s.p).at.forEach(({ f, y }, k) => {
        if (f <= 0.001) return;
        const l = layers[k];
        const cx = W / 2 + s.pull[k] * PULL * u;
        const level = clamp((f - 0.02) / 0.8) * l.height;
        disc(cx, y, R - 2, '#0c0c0a');
        x.fillRect(cx - (R - 2) * u, Y(y + level, 0), (R - 2) * 2 * u, level * cos * u);
        l.bricks.forEach((b, i) => {
          const t = clamp((f - b.at) / 0.24);
          const th = b.theta + s.turn;
          const face = Math.cos(th);
          if (t <= 0 || face < 0.02) return;
          const r = R + out(b);
          const w = l.width * face * u;
          const h = l.ring * 0.84;
          const light = 0.34 + 0.72 * clamp(Math.sin(th) * -0.45 + face * 0.75);
          x.fillStyle = rgb(tones[k][i].map((v) => Math.round(v * light)) as Rgb);
          x.fillRect(cx + Math.sin(th) * r * u - w / 2, Y(y + b.ring * l.ring + h + (1 - ease(t)) * FALL, face * r), Math.max(0.5, w), h * cos * u);
        });
        if (f > 0.8) disc(cx, y + l.height, R - 0.6, '#1f1f19');
      });
    },
    dispose() {},
  };
}
