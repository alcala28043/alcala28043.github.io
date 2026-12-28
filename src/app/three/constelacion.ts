import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';

/* Paleta "obsidiana y oro" (imagen de referencia): masa de vidrio oscuro,
   red neural dorada, rim blanco-azulado frío en las crestas de los giros */
const COLOR_FONDO = 0x06070c;
const COLOR_CORTEZA = 0x232836;
const COLOR_CEREBELO = 0x1f2430;
const COLOR_TALLO = 0x1d222d;
const COLOR_ORO = '#ffb85c';
const COLOR_ORO_CLARO = '#ffe9c4';

/* Geometría de la corteza */
const DETALLE_CORTEZA = 48; // subdivisiones del icosaedro base
const DETALLE_CEREBELO = 26;
/* Macro-forma del cerebro: unión suave (SDF) de elipsoides.
   El cerebro es alargado en Z; los temporales dan la estantería inferior. */
const CEREBRO = { cy: 0.02, cz: -0.05, rx: 0.68, ry: 0.8, rz: 1.02 };
const TEMPORAL = { cx: 0.42, cy: -0.4, cz: 0.22, rx: 0.28, ry: 0.26, rz: 0.52 };
const K_UNION = 0.14; // suavizado de la unión cerebrum↔temporal
const AMPL_PLIEGUE = 0.1; // relieve de giros bulbosos y surcos profundos
const SEMILLA = 20261228; // PRNG determinista: misma forma en cada carga

/* Capa neural (partículas sobre la corteza) */
const N_NODOS = 240;
const NUM_SENALES = 70;
const K_VECINOS = 3;
const DIST_ARISTA = 0.5;
const TAM_NODO = 0.035;
const TAM_SENAL = 0.09;

/* Movimiento regional: estirado orgánico + escala al activarse */
const AMPL_MOVIMIENTO = 0.35;
const ESCALA_EXTRA = 0.06;
const PISO_NODO = 0.42; // los nodos nunca se apagan del todo
const AMPL_NODO = 0.75;

/* Activación regional por scroll: frontal → parietal → occipital → cerebelo → tallo */
const SIGMA_REGION = 0.11;
const CENTROS_ACTIVACION = [0.16, 0.38, 0.6, 0.82, 0.97];
const DIR_REGION: [number, number, number][] = [
  [0, 0.1, 0.3], [0, 0.3, 0], [0, 0.05, -0.3], [0, -0.22, -0.18], [0, -0.3, 0],
];

export interface OpcionesMotor {
  /** true → un solo fotograma estático por cambio de progreso, sin bucle RAF */
  movimientoReducido?: boolean;
}

export interface MotorConstelacion {
  arrancar(): void;
  detener(): void;
  actualizarProgreso(progreso: number): void;
  actualizarPuntero(x: number, y: number): void;
  redimensionar(ancho: number, alto: number): void;
  liberar(): void;
}

interface PuntoRed {
  posicion: THREE.Vector3;
  normal: THREE.Vector3;
  tono: number; // 0..1, tinte espacial (más arriba → más ámbar)
  fase: number;
  region: number; // 0 frontal, 1 parietal, 2 occipital, 3 cerebelo, 4 tallo
}

interface Senal {
  tramo: number;
  t: number;
  velocidad: number;
}

/* PRNG determinista (mulberry32): la forma es estable entre cargas */
function crearAzar(semilla: number): () => number {
  let a = semilla >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* ── Ruido de valor 3D determinista + fbm ──
   Los pliegues del cerebro salen de las curvas de nivel de este campo
   (un laberinto suavizado), como los giros reales de la corteza. */
function hash3(x: number, y: number, z: number): number {
  let n = Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(z, 1274126177) + SEMILLA;
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function ruido3(x: number, y: number, z: number): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const zi = Math.floor(z);
  const xf = x - xi;
  const yf = y - yi;
  const zf = z - zi;
  const u = xf * xf * (3 - 2 * xf);
  const v = yf * yf * (3 - 2 * yf);
  const w = zf * zf * (3 - 2 * zf);
  const c = (dx: number, dy: number, dz: number): number => hash3(xi + dx, yi + dy, zi + dz) * 2 - 1;
  const x00 = c(0, 0, 0) + (c(1, 0, 0) - c(0, 0, 0)) * u;
  const x10 = c(0, 1, 0) + (c(1, 1, 0) - c(0, 1, 0)) * u;
  const x01 = c(0, 0, 1) + (c(1, 0, 1) - c(0, 0, 1)) * u;
  const x11 = c(0, 1, 1) + (c(1, 1, 1) - c(0, 1, 1)) * u;
  const y0 = x00 + (x10 - x00) * v;
  const y1 = x01 + (x11 - x01) * v;
  return y0 + (y1 - y0) * w;
}

function fbm3(x: number, y: number, z: number, octavas = 3): number {
  let suma = 0;
  let amp = 0.55;
  let f = 1;
  let norm = 0;
  for (let o = 0; o < octavas; o++) {
    suma += amp * ruido3(x * f, y * f, z * f);
    norm += amp;
    amp *= 0.5;
    f *= 2.1;
  }
  return suma / norm;
}

function suavidad(a: number, b: number, t: number): number {
  const k = Math.min(1, Math.max(0, (t - a) / (b - a)));
  return k * k * (3 - 2 * k);
}

/* ── Campo de pliegues: mesetas tanh → giros redondos y bulbosos
   (como la imagen de referencia), transiciones rápidas → surcos profundos.
   La deformación del dominio (warp) hace que los giros serpenteen en vez
   de quedar como bolas apelmazadas. ── */
function pliegues(x: number, y: number, z: number): number {
  // Base de baja frecuencia: celdas grandes → pliegues bulbosos
  const n1 = fbm3(x * 1.35 + 3.1, y * 1.5 + 1.7, z * 1.35, 2);
  // Warp suave del dominio: los giros se enroscan sin perder redondez
  const wx = ruido3(x * 2.4 + 7.7, y * 2.4, z * 2.4);
  const wy = ruido3(x * 2.4, y * 2.4 + 2.9, z * 2.4);
  const wz = ruido3(x * 2.4, y * 2.4, z * 2.4 + 5.3);
  // Detalle medio para la textura fina de la superficie
  const n2 = fbm3((x + 0.3 * wx) * 3.0 + 11.3, (y + 0.3 * wy) * 3.3 + 7.1, (z + 0.3 * wz) * 3.0 + 3.7, 2);
  return 0.82 * Math.tanh(4.2 * n1) + 0.18 * Math.tanh(4.6 * n2);
}

/* Pesos regionales suaves según la posición (corteza, tipo 0) */
function pesosCorteza(z: number): [number, number, number] {
  const wf = suavidad(0.3, 0.7, z);
  const wo = 1 - suavidad(-0.7, -0.3, z);
  return [wf, Math.max(0, 1 - wf - wo), wo];
}

/* ── Geometrías del cerebro ──
   Cada una lleva atributos: `tipo` (0 corteza, 1 cerebelo, 2 tallo)
   y `ocl` (oclusión de surco: 0 fondo → 1 cresta de giro). */

function soldar(geo: THREE.BufferGeometry): THREE.BufferGeometry {
  geo.deleteAttribute('normal');
  geo.deleteAttribute('uv');
  return mergeVertices(geo, 1e-4);
}

/* ── SDF del macro-perfil: elipsoide cerebral + dos lóbulos temporales ── */
function sdfElipsoide(
  x: number, y: number, z: number,
  cx: number, cy: number, cz: number,
  rx: number, ry: number, rz: number
): number {
  const px = (x - cx) / rx, py = (y - cy) / ry, pz = (z - cz) / rz;
  const k0 = Math.hypot(px, py, pz);
  if (k0 < 1e-6) return -Math.min(rx, ry, rz);
  const k1 = Math.hypot(px / rx, py / ry, pz / rz);
  return (k0 * (k0 - 1)) / k1;
}

function smin(a: number, b: number, k: number): number {
  const h = Math.max(0, k - Math.abs(a - b)) / k;
  return Math.min(a, b) - h * h * k * 0.25;
}

function sdfCorteza(x: number, y: number, z: number): number {
  const c = sdfElipsoide(x, y, z, 0, CEREBRO.cy, CEREBRO.cz, CEREBRO.rx, CEREBRO.ry, CEREBRO.rz);
  const t = sdfElipsoide(Math.abs(x), y, z, TEMPORAL.cx, TEMPORAL.cy, TEMPORAL.cz, TEMPORAL.rx, TEMPORAL.ry, TEMPORAL.rz);
  return smin(c, t, K_UNION);
}

/* Rayo desde el origen + bisección hasta la superficie del SDF.
   Devuelve punto base y normal (gradiente central del SDF). */
function superficieCorteza(dx: number, dy: number, dz: number): {
  px: number; py: number; pz: number; nx: number; ny: number; nz: number; f: number;
} {
  let tIn = 0;
  let hit = -1;
  for (let t = 0.02; t <= 1.7; t += 0.035) {
    if (sdfCorteza(dx * t, dy * t, dz * t) < 0) tIn = t;
    else if (tIn > 0) { hit = t; break; }
  }
  if (hit < 0) hit = tIn;
  let a = Math.max(0.02, hit - 0.04), b = hit;
  for (let i = 0; i < 14; i++) {
    const m = (a + b) / 2;
    if (sdfCorteza(dx * m, dy * m, dz * m) < 0) a = m; else b = m;
  }
  const t = (a + b) / 2;
  const px = dx * t, py = dy * t, pz = dz * t;
  const h = 0.0025;
  let nx = sdfCorteza(px + h, py, pz) - sdfCorteza(px - h, py, pz);
  let ny = sdfCorteza(px, py + h, pz) - sdfCorteza(px, py - h, pz);
  let nz = sdfCorteza(px, py, pz + h) - sdfCorteza(px, py, pz - h);
  const ln = Math.hypot(nx, ny, nz) || 1;
  return { px, py, pz, nx: nx / ln, ny: ny / ln, nz: nz / ln, f: pliegues(px, py, pz) };
}

/* Corteza: superficie trazada por ray-casting sobre el SDF (macro-forma
   real: cerebro alargado + estantería temporal) con pliegues y fisura */
function construirCorteza(): THREE.BufferGeometry {
  const geo = soldar(new THREE.IcosahedronGeometry(1, DETALLE_CORTEZA));
  const pos = geo.getAttribute('position') as THREE.BufferAttribute;
  const n = pos.count;
  const ocl = new Float32Array(n);
  const tipo = new Float32Array(n);
  const oro = new Float32Array(n);
  const v = new THREE.Vector3();
  for (let i = 0; i < n; i++) {
    v.fromBufferAttribute(pos, i);
    const d = v.clone().normalize(); // dirección sobre la esfera unitaria
    const s = superficieCorteza(d.x, d.y, d.z);
    // fisura longitudinal: hendidura en la línea media, se desvanece abajo
    const puerta = suavidad(-0.2, 0.5, s.py);
    const fis = 1 - 0.62 * Math.exp(-((s.px / 0.08) ** 2)) * puerta;
    const hendidura = 0.075 * Math.exp(-((s.px / 0.1) ** 2)) * puerta;
    const r = AMPL_PLIEGUE * s.f * fis - hendidura;
    pos.setXYZ(i, s.px + s.nx * r, s.py + s.ny * r, s.pz + s.nz * r);
    ocl[i] = suavidad(0.06, 0.62, Math.abs(s.f));
    tipo[i] = 0;
  }
  geo.setAttribute('ocl', new THREE.BufferAttribute(ocl, 1));
  geo.setAttribute('tipo', new THREE.BufferAttribute(tipo, 1));
  geo.setAttribute('oro', new THREE.BufferAttribute(oro, 1));
  geo.computeVertexNormals();
  return geo;
}

/* Cerebelo: folias finas paralelas (ruido anisótropo) */
function construirCerebelo(): THREE.BufferGeometry {
  const geo = soldar(new THREE.IcosahedronGeometry(1, DETALLE_CEREBELO));
  const pos = geo.getAttribute('position') as THREE.BufferAttribute;
  const n = pos.count;
  const ocl = new Float32Array(n);
  const tipo = new Float32Array(n);
  const oro = new Float32Array(n);
  const SX = 0.46, SY = 0.33, SZ = 0.4;
  for (let i = 0; i < n; i++) {
    const ux = pos.getX(i), uy = pos.getY(i), uz = pos.getZ(i);
    const ln = Math.hypot(ux, uy, uz) || 1;
    const r = ruido3(ux * 2.4 + 5, uy * 9.5, uz * 2.4);
    const f = Math.tanh(4.4 * r);
    const d = 0.052 * f; // folias: relieve absoluto a lo largo de la radial
    pos.setXYZ(i, (ux / ln) * (SX + d), (uy / ln) * (SY + d), (uz / ln) * (SZ + d));
    ocl[i] = suavidad(0.1, 0.75, Math.abs(f));
    // Oro solo en el filo de la folia: banda estrecha del ruido, no la meseta
    oro[i] = suavidad(0.15, 0.2, Math.abs(r)) * (1 - suavidad(0.24, 0.3, Math.abs(r)));
    tipo[i] = 1;
  }
  geo.translate(0, -0.56, -0.6);
  geo.setAttribute('ocl', new THREE.BufferAttribute(ocl, 1));
  geo.setAttribute('tipo', new THREE.BufferAttribute(tipo, 1));
  geo.setAttribute('oro', new THREE.BufferAttribute(oro, 1));
  geo.computeVertexNormals();
  return geo;
}

/* Tallo: haz grueso de fibras (crestas radiales) con bulbo (proto) arriba;
   la cabeza queda embebida en la base del cerebro para integrarse */
function construirTallo(): THREE.BufferGeometry {
  const geo = new THREE.CylinderGeometry(0.14, 0.2, 0.62, 26, 12);
  const pos = geo.getAttribute('position') as THREE.BufferAttribute;
  const n = pos.count;
  const ocl = new Float32Array(n);
  const tipo = new Float32Array(n);
  const oro = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    // bulbo del proto: ensancha cerca del extremo superior
    const proto = 1 + 0.38 * Math.exp(-(((y - 0.24) / 0.15) ** 2));
    // haz de fibras: crestas verticales sutiles alrededor del tubo
    const ang = Math.atan2(z, x);
    const fibras = 1 + 0.09 * Math.sin(ang * 7 + y * 2);
    pos.setX(i, x * proto * fibras);
    pos.setZ(i, z * proto * fibras * 0.88);
    ocl[i] = 0.7;
    oro[i] = suavidad(0.86, 0.985, Math.sin(ang * 7 + y * 2)); // fibras en oro, línea fina
    tipo[i] = 2;
  }
  geo.rotateX(0.18);
  geo.translate(0, -0.78, -0.26);
  geo.setAttribute('ocl', new THREE.BufferAttribute(ocl, 1));
  geo.setAttribute('tipo', new THREE.BufferAttribute(tipo, 1));
  geo.setAttribute('oro', new THREE.BufferAttribute(oro, 1));
  geo.computeVertexNormals();
  return geo;
}

/* Nodos de la red neural: muestreo parejo sobre la corteza deformada */
interface MuestraRed {
  puntos: PuntoRed[];
  aristas: [number, number][];
}

function construirRed(): MuestraRed {
  const azar = crearAzar(SEMILLA ^ 0x9e3779b9);
  const oro = Math.PI * (3 - Math.sqrt(5));
  const candidatos = 1100;
  const aceptados: PuntoRed[] = [];
  for (let i = 0; i < candidatos; i++) {
    const y = 1 - (2 * (i + 0.5)) / candidatos;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const th = oro * i;
    const dx = Math.cos(th) * r, dz = Math.sin(th) * r;
    const s = superficieCorteza(dx, y, dz);
    // fuera de la zona del cerebelo/tallo y de la fisura exacta
    if (s.py < -0.52 && s.pz < -0.25) continue;
    if (Math.abs(s.px) < 0.03 && s.py > 0.6) continue;
    const puerta = suavidad(-0.2, 0.5, s.py);
    const fis = 1 - 0.62 * Math.exp(-((s.px / 0.08) ** 2)) * puerta;
    const hendidura = 0.075 * Math.exp(-((s.px / 0.1) ** 2)) * puerta;
    const rr = AMPL_PLIEGUE * s.f * fis - hendidura + 0.03; // leve vuelo sobre la superficie
    const px = s.px + s.nx * rr, py = s.py + s.ny * rr, pz = s.pz + s.nz * rr;
    const [wf, wp, wo] = pesosCorteza(pz);
    const region = wf >= wp && wf >= wo ? 0 : wo >= wp ? 2 : 1;
    aceptados.push({
      posicion: new THREE.Vector3(px, py, pz),
      normal: new THREE.Vector3(s.nx, s.ny, s.nz),
      tono: Math.min(1, Math.max(0, 0.5 + py / 2.6)),
      fase: azar() * Math.PI * 2,
      region,
    });
  }
  // Aclareo a paso uniforme: el orden fibonacci pone la latitud según el
  // índice, así que tomar solo los primeros N_NODOS los amontonaría
  // en la coronilla; se recorren todos y se adelgaza cada `paso`.
  const paso = Math.max(1, Math.floor(aceptados.length / N_NODOS));
  const puntos = aceptados.filter((_, i) => i % paso === 0);
  // kNN simétrico con tope de distancia
  const vistos = new Set<string>();
  const aristas: [number, number][] = [];
  for (let i = 0; i < puntos.length; i++) {
    const dists: [number, number][] = [];
    for (let j = 0; j < puntos.length; j++) {
      if (i === j) continue;
      dists.push([puntos[i].posicion.distanceTo(puntos[j].posicion), j]);
    }
    dists.sort((a, b) => a[0] - b[0]);
    for (let k = 0; k < K_VECINOS && k < dists.length; k++) {
      if (dists[k][0] > DIST_ARISTA) break;
      const j = dists[k][1];
      const clave = i < j ? `${i}-${j}` : `${j}-${i}`;
      if (!vistos.has(clave)) {
        vistos.add(clave);
        aristas.push(i < j ? [i, j] : [j, i]);
      }
    }
  }
  return { puntos, aristas };
}

/* ── GLSL compartido: el mismo desplazamiento regional en malla,
   nodos, aristas y señales (espejo exacto de las constantes CPU) ── */
const GLSL_DESC = /* glsl */ `
uniform float uAct[5];
uniform float uAmpl;
uniform float uEscala;
const vec3 D0 = vec3(${DIR_REGION[0].join(', ')});
const vec3 D1 = vec3(${DIR_REGION[1].join(', ')});
const vec3 D2 = vec3(${DIR_REGION[2].join(', ')});
const vec3 D3 = vec3(${DIR_REGION[3].join(', ')});
const vec3 D4 = vec3(${DIR_REGION[4].join(', ')});
vec3 desplazaRegional(vec3 p, float tipo, out float act) {
  vec3 d = vec3(0.0);
  if (tipo > 1.5) {
    act = uAct[4];
    d = D4;
  } else if (tipo > 0.5) {
    act = uAct[3];
    d = D3;
  } else {
    float wf = smoothstep(0.3, 0.7, p.z);
    float wo = 1.0 - smoothstep(-0.7, -0.3, p.z);
    float wp = max(0.0, 1.0 - wf - wo);
    act = wf * uAct[0] + wp * uAct[1] + wo * uAct[2];
    d = wf * D0 + wp * D1 + wo * D2;
  }
  return p * (1.0 + act * uEscala) + d * (act * uAmpl);
}
`;

/* Material único de la masa cerebral: color base según tipo,
   luz clave cálida con envolvente suave, rim teal y oclusión de surco. */
function crearMaterialMasa(uniforms: Record<string, THREE.IUniform>): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms,
    vertexShader:
      GLSL_DESC +
      /* glsl */ `
      attribute float tipo;
      attribute float ocl;
      attribute float oro;
      varying vec3 vN;
      varying vec3 vVista;
      varying float vOcl;
      varying float vAct;
      varying float vProf;
      varying float vTipo;
      varying float vOro;
      void main() {
        float act;
        vec3 p = desplazaRegional(position, tipo, act);
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        vProf = -mv.z;
        vN = normalize(normalMatrix * normal);
        vVista = mv.xyz;
        vOcl = ocl;
        vAct = act;
        vTipo = tipo;
        vOro = oro;
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColCorteza;
      uniform vec3 uColCerebelo;
      uniform vec3 uColTallo;
      uniform vec3 uFondo;
      uniform float uFogNear;
      uniform float uFogFar;
      varying vec3 vN;
      varying vec3 vVista;
      varying float vOcl;
      varying float vAct;
      varying float vProf;
      varying float vTipo;
      varying float vOro;
      void main() {
        vec3 base = vTipo < 0.5 ? uColCorteza : (vTipo < 1.5 ? uColCerebelo : uColTallo);
        vec3 N = normalize(vN);
        vec3 V = normalize(-vVista);
        // Luces ancladas a la cámara (espacio de vista): el perfil siempre
        // recibe la misma envolvente obsidiana desde cualquier órbita
        vec3 L1 = normalize(vec3(0.45, 0.72, 0.52));
        vec3 L2 = normalize(vec3(-0.62, -0.12, 0.42));
        float dif1 = clamp((dot(N, L1) + 0.4) / 1.4, 0.0, 1.0);
        float dif2 = clamp(dot(N, L2), 0.0, 1.0);
        // Rim de vidrio: blanco-azulado frío solo en crestas expuestas y silueta
        float rim = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 5.0) * mix(0.35, 1.0, vOcl);
        vec3 H = normalize(L1 + V);
        // Doble especular obsidiana: lustre cálido tenue + highlight frío fino en crestas
        float nh = clamp(dot(N, H), 0.0, 1.0);
        float specCalido = pow(nh, 32.0) * 0.035;
        float specFrio = pow(nh, 120.0) * 0.20;
        vec3 amb = mix(vec3(0.016, 0.019, 0.034), vec3(0.038, 0.042, 0.060), N.y * 0.5 + 0.5);
        vec3 luz = amb
          + vec3(1.0, 0.84, 0.62) * 0.55 * dif1
          + vec3(0.45, 0.62, 0.95) * 0.22 * dif2;
        vec3 col = base * luz * mix(0.30, 1.0, vOcl);
        col += vec3(1.0, 0.88, 0.66) * specCalido;
        col += vec3(0.78, 0.88, 1.0) * (specFrio + rim * 0.46);
        // Glow dorado de la región activada por el scroll
        col += vec3(1.0, 0.66, 0.28) * vAct * 0.09 * mix(0.06, 1.0, vOcl);
        // Trazas doradas fijas: folias del cerebelo y fibras del tallo
        col += vec3(1.0, 0.62, 0.25) * vOro * (0.5 + 0.45 * vAct);
        float f = smoothstep(uFogNear, uFogFar, vProf);
        col = mix(col, uFondo, f);
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
}

/* Nodos: puntos suaves con brillo con piso (nunca desaparecen) */
function crearMaterialNodos(uniforms: Record<string, THREE.IUniform>): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    vertexShader:
      GLSL_DESC +
      /* glsl */ `
      attribute float fase;
      attribute float tono;
      uniform float uTiempo;
      uniform float uTam;
      uniform float uPx;
      uniform float uPiso;
      uniform float uAmplNodo;
      varying float vBrillo;
      varying float vTono;
      varying float vHot;
      void main() {
        float act;
        vec3 p = desplazaRegional(position, 0.0, act);
        float pulso = 0.78 + 0.22 * sin(uTiempo * 1.4 + fase * 3.0);
        float rnd = fract(sin(fase * 91.7) * 47453.5);
        float hot = step(0.78, rnd); // ~22% de nodos calientes que rebosan al bloom
        vBrillo = (uPiso + uAmplNodo * act) * pulso * (1.0 + hot * 0.8);
        vTono = tono;
        vHot = hot;
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        gl_PointSize = uTam * (1.0 + act * 0.55 + hot * 0.15) * uPx / max(0.1, -mv.z);
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uOro;
      uniform vec3 uOroClaro;
      varying float vBrillo;
      varying float vTono;
      varying float vHot;
      void main() {
        float d = length(gl_PointCoord - 0.5);
        float a = smoothstep(0.28, 0.03, d); // halo compacto: sin neblina aditiva
        vec3 col = mix(uOro, uOroClaro, vTono * 0.6) * vBrillo;
        // núcleo cálido en los nodos calientes: chispa que florece
        col += vec3(1.0, 0.82, 0.5) * vHot * smoothstep(0.12, 0.02, d) * 0.5;
        gl_FragColor = vec4(col, a * min(1.0, vBrillo));
      }
    `,
  });
}

/* Aristas: líneas tenues que se encienden con la región activa */
function crearMaterialAristas(uniforms: Record<string, THREE.IUniform>): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    vertexShader:
      GLSL_DESC +
      /* glsl */ `
      varying float vAct;
      void main() {
        float act;
        vec3 p = desplazaRegional(position, 0.0, act);
        vAct = act;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uOro;
      varying float vAct;
      void main() {
        gl_FragColor = vec4(uOro * (0.8 + vAct * 0.8), 0.3 + vAct * 0.3);
      }
    `,
  });
}

/* Señales: chispas que viajan entre dos nodos (mezcla en shader) */
function crearMaterialSenales(uniforms: Record<string, THREE.IUniform>): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    vertexShader:
      GLSL_DESC +
      /* glsl */ `
      attribute vec3 aA;
      attribute vec3 aB;
      attribute float aT;
      uniform float uTam;
      uniform float uPx;
      varying float vAct;
      void main() {
        float actA, actB;
        vec3 pA = desplazaRegional(aA, 0.0, actA);
        vec3 pB = desplazaRegional(aB, 0.0, actB);
        vec3 p = mix(pA, pB, aT);
        vAct = max(actA, actB);
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        gl_PointSize = uTam * (1.0 + vAct * 0.4) * uPx / max(0.1, -mv.z);
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uSenal;
      varying float vAct;
      void main() {
        float d = length(gl_PointCoord - 0.5);
        float a = smoothstep(0.5, 0.05, d);
        vec3 col = uSenal * (0.85 + vAct * 0.5);
        gl_FragColor = vec4(col, a * (0.55 + vAct * 0.3));
      }
    `,
  });
}

/* Crea el motor completo sobre un <canvas> ya presente en el DOM.
   Lanzará una excepción si WebGL no está disponible: el llamador
   (neural-scene.service) la captura y desactiva la capa 3D. */
export function crearMotor(
  canvas: HTMLCanvasElement,
  opciones: OpcionesMotor = {}
): MotorConstelacion {
  const movimientoReducido = opciones.movimientoReducido ?? false;

  /* ── Renderizador ── */
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;

  /* ── Escena y cámara ── */
  const escena = new THREE.Scene();
  escena.background = new THREE.Color(COLOR_FONDO);
  const camara = new THREE.PerspectiveCamera(55, 1, 0.1, 60);
  camara.position.set(-2.9, 0.35, 0.2); // perfil lateral inicial (hero)

  /* ── Uniformes compartidos (misma referencia en todos los materiales) ── */
  const uAct = { value: [0, 0, 0, 0, 0] as number[] };
  const uAmpl = { value: AMPL_MOVIMIENTO };
  const uEscala = { value: ESCALA_EXTRA };
  const uTiempo = { value: 0 };
  const comunes = { uAct, uAmpl, uEscala, uTiempo };

  const uniMasa = {
    ...comunes,
    uColCorteza: { value: new THREE.Color(COLOR_CORTEZA) },
    uColCerebelo: { value: new THREE.Color(COLOR_CEREBELO) },
    uColTallo: { value: new THREE.Color(COLOR_TALLO) },
    uFondo: { value: new THREE.Color(COLOR_FONDO) },
    uFogNear: { value: 3.2 },
    uFogFar: { value: 8.0 },
  };
  const uniNodos = {
    ...comunes,
    uTam: { value: TAM_NODO },
    uPx: { value: 600 },
    uPiso: { value: PISO_NODO },
    uAmplNodo: { value: AMPL_NODO },
    uOro: { value: new THREE.Color(COLOR_ORO) },
    uOroClaro: { value: new THREE.Color(COLOR_ORO_CLARO) },
  };
  const uniAristas = { ...comunes, uOro: { value: new THREE.Color(COLOR_ORO) } };
  const uniSenales = {
    ...comunes,
    uTam: { value: TAM_SENAL },
    uPx: { value: 600 },
    uSenal: { value: new THREE.Color(COLOR_ORO_CLARO) },
  };

  /* ── Masa cerebral: corteza + cerebelo + tallo, una sola material ── */
  const red = new THREE.Group();
  const matMasa = crearMaterialMasa(uniMasa);
  const geosMasa = [construirCorteza(), construirCerebelo(), construirTallo()];
  for (const g of geosMasa) {
    const m = new THREE.Mesh(g, matMasa);
    m.frustumCulled = false;
    red.add(m);
  }

  /* ── Red neural sobre la corteza ── */
  const { puntos, aristas } = construirRed();
  const geoNodo = new THREE.BufferGeometry();
  const posNodo = new Float32Array(puntos.length * 3);
  const faseNodo = new Float32Array(puntos.length);
  const tonoNodo = new Float32Array(puntos.length);
  puntos.forEach((p, i) => {
    posNodo[i * 3] = p.posicion.x;
    posNodo[i * 3 + 1] = p.posicion.y;
    posNodo[i * 3 + 2] = p.posicion.z;
    faseNodo[i] = p.fase;
    tonoNodo[i] = p.tono;
  });
  geoNodo.setAttribute('position', new THREE.BufferAttribute(posNodo, 3));
  geoNodo.setAttribute('fase', new THREE.BufferAttribute(faseNodo, 1));
  geoNodo.setAttribute('tono', new THREE.BufferAttribute(tonoNodo, 1));
  const matNodo = crearMaterialNodos(uniNodos);
  const nodos = new THREE.Points(geoNodo, matNodo);
  nodos.frustumCulled = false;
  red.add(nodos);

  const geoArista = new THREE.BufferGeometry();
  const posArista = new Float32Array(aristas.length * 6);
  aristas.forEach(([a, b], i) => {
    posArista[i * 6] = puntos[a].posicion.x;
    posArista[i * 6 + 1] = puntos[a].posicion.y;
    posArista[i * 6 + 2] = puntos[a].posicion.z;
    posArista[i * 6 + 3] = puntos[b].posicion.x;
    posArista[i * 6 + 4] = puntos[b].posicion.y;
    posArista[i * 6 + 5] = puntos[b].posicion.z;
  });
  geoArista.setAttribute('position', new THREE.BufferAttribute(posArista, 3));
  const matArista = crearMaterialAristas(uniAristas);
  const lineas = new THREE.LineSegments(geoArista, matArista);
  lineas.frustumCulled = false;
  red.add(lineas);

  /* ── Señales: chispas que recorren aristas (CPU solo gestiona el t) ── */
  const azar = crearAzar(SEMILLA ^ 0x51ab3d);
  const senales: Senal[] = [];
  const bufA = new Float32Array(NUM_SENALES * 3);
  const bufB = new Float32Array(NUM_SENALES * 3);
  const bufT = new Float32Array(NUM_SENALES);
  const posSenial = new Float32Array(NUM_SENALES * 3);

  function fijarSenal(s: number): void {
    const [a, b] = aristas[senales[s].tramo];
    bufA[s * 3] = puntos[a].posicion.x;
    bufA[s * 3 + 1] = puntos[a].posicion.y;
    bufA[s * 3 + 2] = puntos[a].posicion.z;
    bufB[s * 3] = puntos[b].posicion.x;
    bufB[s * 3 + 1] = puntos[b].posicion.y;
    bufB[s * 3 + 2] = puntos[b].posicion.z;
    posSenial[s * 3] = bufA[s * 3];
    posSenial[s * 3 + 1] = bufA[s * 3 + 1];
    posSenial[s * 3 + 2] = bufA[s * 3 + 2];
    bufT[s] = senales[s].t;
  }
  for (let s = 0; s < NUM_SENALES; s++) {
    senales.push({ tramo: Math.floor(azar() * aristas.length), t: azar(), velocidad: 0.22 + azar() * 0.5 });
    fijarSenal(s);
  }

  const geoSenal = new THREE.BufferGeometry();
  geoSenal.setAttribute('position', new THREE.BufferAttribute(posSenial, 3));
  geoSenal.setAttribute('aA', new THREE.BufferAttribute(bufA, 3));
  geoSenal.setAttribute('aB', new THREE.BufferAttribute(bufB, 3));
  const attrT = new THREE.BufferAttribute(bufT, 1);
  attrT.setUsage(THREE.DynamicDrawUsage);
  geoSenal.setAttribute('aT', attrT);
  const matSenal = crearMaterialSenales(uniSenales);
  const chispas = new THREE.Points(geoSenal, matSenal);
  chispas.frustumCulled = false;
  red.add(chispas);

  escena.add(red);

  /* ── Post-procesado: bloom para que el oro de la red resplandezca ── */
  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(escena, camara));
  const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.62, 0.6, 0.52);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  /* ── Estado ── */
  let progreso = 0;
  let objetivoProgreso = 0;
  let tiempoAcumulado = 0;
  let punteroX = 0; // −1..1
  let punteroY = 0; // −1..1
  let activo = false;
  let visible = true;
  let idSolicitud = 0;
  let ultimoFotograma = 0;

  /* Un fotograma de animación: activa regiones, hace viajar las señales
     y orbita la cámara de frente (frente → parietal → occipital). */
  function actualizarFotograma(dt: number) {
    tiempoAcumulado += dt;
    progreso += (objetivoProgreso - progreso) * Math.min(1, dt * 4);

    // Actividad gaussiana por región según el progreso del scroll.
    // Rampa global: en el hero (progreso≈0) el cerebro es obsidiana pura;
    // la actividad solo emerge conforme se avanza en el scroll.
    const tRampa = Math.min(1, Math.max(0, (progreso - 0.02) / 0.14));
    const rampa = tRampa * tRampa * (3 - 2 * tRampa); // smoothstep
    const act = uAct.value;
    for (let i = 0; i < 5; i++) {
      const d = (progreso - CENTROS_ACTIVACION[i]) / SIGMA_REGION;
      act[i] = Math.exp(-d * d) * rampa;
    }
    uTiempo.value = tiempoAcumulado;

    // Las señales avanzan por su arista; al llegar, saltan a otra
    for (let s = 0; s < senales.length; s++) {
      const sen = senales[s];
      sen.t += sen.velocidad * dt;
      if (sen.t >= 1) {
        sen.tramo = Math.floor(Math.random() * aristas.length);
        sen.t = 0;
        sen.velocidad = 0.22 + Math.random() * 0.5;
        fijarSenal(s);
      }
      bufT[s] = sen.t;
    }
    attrT.needsUpdate = true;

    // Órbita en dos barridos: parte de PERFIL lateral en el hero (la
    // silueta del cerebro se lee de side), gira al frontal (~0.2) y da la
    // vuelta a la nuca (~0.62) para que la región activada por el scroll
    // quede siempre de frente. Al final baja y mira al cerebelo/tallo.
    const parallax = movimientoReducido ? 0 : 1;
    const barrido =
      suavidad(0, 0.2, progreso) * 1.62 + suavidad(0.35, 0.62, progreso) * 3.14;
    const ang =
      -1.62 + barrido + Math.sin(tiempoAcumulado * 0.05) * 0.05 + punteroX * 0.1 * parallax;
    const radio = 2.9 - progreso * 0.4;
    camara.position.set(
      Math.sin(ang) * radio,
      0.35 - progreso * 0.55 + Math.sin(tiempoAcumulado * 0.04) * 0.07 - punteroY * 0.45 * parallax,
      Math.cos(ang) * radio
    );
    camara.lookAt(0, -0.12 - progreso * 0.28, -0.35 * progreso);

    // Vaivén organicista del conjunto, muy contenido
    red.rotation.y = Math.sin(tiempoAcumulado * 0.06) * 0.05;
    red.rotation.x = Math.sin(tiempoAcumulado * 0.11) * 0.02;
    red.position.y = Math.sin(tiempoAcumulado * 0.08) * 0.04;
  }

  /* ── Fotograma estático (movimiento reducido) ──
     Sin bucle RAF: se pinta una vez por cambio de progreso. */
  function renderizarEstatico() {
    progreso = objetivoProgreso;
    actualizarFotograma(0);
    composer.render();
  }

  /* ── Bucle de animación con requestAnimationFrame ──
     Se detiene solo cuando la pestaña queda oculta. */
  function bucle(ahora: number) {
    if (!activo) return;
    if (!visible) {
      idSolicitud = 0; // pausa hasta que la pestaña vuelva a estar visible
      return;
    }
    idSolicitud = requestAnimationFrame(bucle);
    const dt = Math.min(0.05, (ahora - ultimoFotograma) / 1000);
    ultimoFotograma = ahora;
    actualizarFotograma(dt);
    composer.render();
  }

  function arrancar() {
    if (activo) return;
    activo = true;
    if (movimientoReducido) {
      renderizarEstatico();
      return;
    }
    ultimoFotograma = performance.now();
    idSolicitud = requestAnimationFrame(bucle);
  }

  function detener() {
    activo = false;
    if (idSolicitud) {
      cancelAnimationFrame(idSolicitud);
      idSolicitud = 0;
    }
  }

  function cambioVisibilidad() {
    visible = document.visibilityState !== 'hidden';
    if (visible && activo && !movimientoReducido && idSolicitud === 0) {
      ultimoFotograma = performance.now();
      idSolicitud = requestAnimationFrame(bucle);
    }
  }

  /* ── Redimensionado ── */
  function redimensionar(ancho: number, alto: number) {
    const w = Math.max(1, Math.floor(ancho));
    const h = Math.max(1, Math.floor(alto));
    renderer.setSize(w, h, false); // el canvas se ajusta por CSS
    camara.aspect = w / h;
    camara.updateProjectionMatrix();
    composer.setSize(w, h);
    // tamaño de puntos en píxeles de dispositivo: alto buffers / (2·tan(fov/2))
    const px = (h * renderer.getPixelRatio()) / (2 * Math.tan((55 * Math.PI) / 360));
    uniNodos.uPx.value = px;
    uniSenales.uPx.value = px;
    if (movimientoReducido && activo) renderizarEstatico();
  }

  /* ── Liberación de recursos ── */
  function liberar() {
    detener();
    document.removeEventListener('visibilitychange', cambioVisibilidad);
    for (const g of geosMasa) g.dispose();
    geoNodo.dispose();
    geoArista.dispose();
    geoSenal.dispose();
    matMasa.dispose();
    matNodo.dispose();
    matArista.dispose();
    matSenal.dispose();
    composer.dispose();
    renderer.dispose();
  }

  /* Tamaño inicial si el canvas ya tiene dimensiones en el DOM */
  if (canvas.clientWidth > 0 && canvas.clientHeight > 0) {
    redimensionar(canvas.clientWidth, canvas.clientHeight);
  }

  document.addEventListener('visibilitychange', cambioVisibilidad);

  return {
    arrancar,
    detener,
    actualizarProgreso(valor: number) {
      objetivoProgreso = Math.min(1, Math.max(0, valor));
      if (movimientoReducido && activo) renderizarEstatico();
    },
    actualizarPuntero(x: number, y: number) {
      punteroX = Math.min(1, Math.max(-1, x));
      punteroY = Math.min(1, Math.max(-1, y));
    },
    redimensionar,
    liberar,
  };
}