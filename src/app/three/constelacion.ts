/* La constelación — motor 3D de kpucha.dev
   Cerebro estilizado en nodos y aristas que evoluciona con el scroll.
   Módulo puro (sin Angular); se carga de forma perezosa. */
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

/* Parámetros del cerebro: perfil anatómico sagital extruido en 3D.
   z = frente(+)/occipital(−), y = arriba(+)/abajo(−), x = lateral. */
const PERFIL: [number, number][] = [
  [2.02, 0.1], [1.86, 0.6], [1.24, 1.06], [0.42, 1.34],
  [-0.4, 1.3], [-1.18, 0.92], [-1.66, 0.5], [-1.92, -0.02],
  [-1.58, -0.4], [-1.28, -0.54], [-0.8, -0.7], [0.05, -0.88],
  [0.85, -0.74], [1.55, -0.44], [1.92, -0.16],
];
const PASOS_CURVA = 6; // muestras Catmull-Rom por tramo del perfil
const FISURA = 0.16; // semielipse lateral por hemisferio
const ANCHO = 1.12; // semianchura lateral máxima (abombamiento del hemisferio)
const N_RELLENO = 200; // nodos de relleno (volumen con pliegues)
const N_INTERIOR = 50; // nodos internos (red neuronal interna)
const PUNTOS_CEREBELO = 55;
const PUNTOS_TALLO = 13;
const CEREBELO = { z: -1.28, y: -0.95, rz: 0.5, ry: 0.34, ancho: 0.72 };
const COLOR_FONDO = 0x07080d;
const COLOR_ACENTO = '#46e8c2';
const COLOR_AMBAR = '#ffb054';
const NUM_SENALES = 100;
const K_VECINOS = 3; // vecinos más cercanos por nodo de superficie/cerebelo
const K_INTERNOS = 4; // conexiones por nodo interno (cuerdas largas)
const DIST_SUP_ARISTA = 0.62; // tope de distancia en superficie
const DIST_CER_ARISTA = 0.5; // tope de distancia en cerebelo (folias cortas)
const DIST_INT_ARISTA = 1.5; // tope de distancia de las cuerdas internas
const DIST_TALLO_ARISTA = 1.2; // tope para unir el tallo con la red
const PISO_BRILLO = 0.22; // reposo oscuro: el resto del cerebro queda apenas insinuado
const AMPL_BRILLO = 1.25; // realce máximo de una región activada (contraste alto)
const SIGMA_REGION = 0.13; // anchura gaussiana de la activación regional
/* Scroll de máxima activación por región: frontal → parietal → occipital → cerebelo → tallo */
const CENTROS_ACTIVACION = [0.1, 0.36, 0.62, 0.88, 0.97];
const AMPL_MOVIMIENTO = 0.85; // desplazamiento de la región al activarse (× dir)
const ESCALA_ACTIVADA = 0.85; // escala extra de los nodos al activarse
const SEMILLA = 20261228; // PRNG determinista: misma forma en cada carga
/* Dirección en la que cada región "se mueve" cuando se ilumina */
const DIR_REGION: [number, number, number][] = [
  [0, 0.1, 0.3], [0, 0.3, 0], [0, 0.05, -0.3], [0, -0.22, -0.18], [0, -0.3, 0],
];
const DIR_VECTOR = DIR_REGION.map(([x, y, z]) => new THREE.Vector3(x, y, z));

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
  tono: number; // 0..1, tinte espacial (más arriba → más ámbar)
  fase: number;
  tipo: number; // 0 superficie, 1 interno, 2 cerebelo, 3 tallo
  region: number; // 0 frontal, 1 parietal, 2 occipital, 3 cerebelo, 4 tallo
  brillo: number; // 0..1, modulación base por pliegues y surcos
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

/* Curva cerrada Catmull-Rom del perfil sagital, muestreada */
function muestrearPerfil(): [number, number][] {
  const n = PERFIL.length;
  const pts: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    const p0 = PERFIL[(i - 1 + n) % n];
    const p1 = PERFIL[i];
    const p2 = PERFIL[(i + 1) % n];
    const p3 = PERFIL[(i + 2) % n];
    for (let s = 0; s < PASOS_CURVA; s++) {
      const t = s / PASOS_CURVA;
      const t2 = t * t;
      const t3 = t2 * t;
      pts.push([
        0.5 * (2 * p1[0] + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3),
        0.5 * (2 * p1[1] + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3),
      ]);
    }
  }
  return pts;
}
const BORDE = muestrearPerfil();

/* Test punto-en-polígono sobre el perfil (ray casting en 2D) */
function dentroPerfil(z: number, y: number): boolean {
  let dentro = false;
  for (let i = 0, j = BORDE.length - 1; i < BORDE.length; j = i++) {
    const [zi, yi] = BORDE[i];
    const [zj, yj] = BORDE[j];
    if (yi > y !== yj > y && z < ((zj - zi) * (y - yi)) / (yj - yi) + zi) dentro = !dentro;
  }
  return dentro;
}

/* Distancia de un punto al contorno del perfil */
function distBorde(z: number, y: number): number {
  let min = Infinity;
  for (let i = 0; i < BORDE.length; i++) {
    const [az, ay] = BORDE[i];
    const [bz, by] = BORDE[(i + 1) % BORDE.length];
    const dz = bz - az;
    const dy = by - ay;
    const t = Math.max(0, Math.min(1, ((z - az) * dz + (y - ay) * dy) / (dz * dz + dy * dy)));
    const d = Math.hypot(z - az - t * dz, y - ay - t * dy);
    if (d < min) min = d;
  }
  return min;
}

/* Pliegues: ruido senoidal en el plano del perfil → giros y surcos visibles */
function pliegues(z: number, y: number): number {
  return (
    0.55 * Math.sin(3.2 * z + 1.3) * Math.sin(4.1 * y - 0.7) +
    0.3 * Math.sin(5.7 * z - 2.2 * y + 1.1) +
    0.15 * Math.sin(8.9 * z + 6.3 * y)
  );
}

/* Surco lateral: banda oscura diagonal (frente ↔ temporal) */
function surcoLateral(z: number, y: number): number {
  const az = 1.05;
  const ay = -0.3;
  const bz = -0.5;
  const by = -0.72;
  const dz = bz - az;
  const dy = by - ay;
  const t = Math.max(0, Math.min(1, ((z - az) * dz + (y - ay) * dy) / (dz * dz + dy * dy)));
  return Math.hypot(z - az - t * dz, y - ay - t * dy) < 0.16 ? 0.35 : 1;
}

/* Región anatómica según la profundidad z (frente en +z) */
function regionDe(z: number): number {
  return z > 0.6 ? 0 : z > -0.7 ? 1 : 2;
}

/* Posiciones deterministas: perfil anatómico extruido en dos hemisferios,
   cerebelo con folias y tallo. `brillo` base sale de pliegues y surcos. */
function construirPuntos(): PuntoRed[] {
  const puntos: PuntoRed[] = [];
  const azar = crearAzar(SEMILLA);
  const agregar = (x: number, y: number, z: number, tipo: number, region: number, brillo: number): void => {
    puntos.push({
      posicion: new THREE.Vector3(x, y, z),
      tono: Math.min(1, Math.max(0, 0.5 + y / 2.6)),
      fase: (puntos.length * 2.399963) % (Math.PI * 2), // razón áurea, variado
      tipo,
      region,
      brillo,
    });
  };

  /* Contorno: puntos pegados al borde del perfil → silueta nítida */
  const CZ = 0.05;
  const CY = 0.2; // centro aproximado del perfil
  for (let i = 0; i < BORDE.length; i++) {
    const [bz, by] = BORDE[i];
    const z = CZ + (bz - CZ) * 0.975 + (azar() - 0.5) * 0.05;
    const y = CY + (by - CY) * 0.975 + (azar() - 0.5) * 0.05;
    const F = pliegues(z, y);
    const br = (0.55 + 0.45 * (0.5 + 0.5 * F)) * surcoLateral(z, y);
    agregar((azar() < 0.5 ? 1 : -1) * (FISURA + 0.06 + 0.05 * Math.max(0, F)), y, z, 0, regionDe(z), br);
  }

  /* Relleno: volumen interior con hemisferios abombados y pliegues */
  let relleno = 0;
  for (let intento = 0; relleno < N_RELLENO && intento < N_RELLENO * 80; intento++) {
    const z = -2.0 + azar() * 4.1;
    const y = -0.95 + azar() * 2.4;
    if (!dentroPerfil(z, y) || distBorde(z, y) < 0.14) continue;
    const gordo = Math.min(1, distBorde(z, y) / 0.5);
    const suave = gordo * gordo * (3 - 2 * gordo); // abombamiento hacia el borde
    const lado = azar() < 0.5 ? 1 : -1;
    const F = pliegues(z, y);
    const xm = FISURA + (ANCHO - FISURA) * suave + 0.07 * F;
    const br = (0.55 + 0.45 * (0.5 + 0.5 * F)) * surcoLateral(z, y);
    agregar(lado * xm, y + 0.03 * F, z, 0, regionDe(z), br);
    relleno++;
  }

  /* Internos: red neuronal profunda (cuerdas largas entre hemisferios) */
  let internos = 0;
  for (let intento = 0; internos < N_INTERIOR && intento < N_INTERIOR * 120; intento++) {
    const z = -2.0 + azar() * 4.1;
    const y = -0.95 + azar() * 2.4;
    if (!dentroPerfil(z, y) || distBorde(z, y) < 0.3) continue;
    const lado = azar() < 0.5 ? 1 : -1;
    agregar(lado * (FISURA + azar() * (ANCHO * 0.7 - FISURA)), y, z, 1, regionDe(z), 1);
    internos++;
  }

  /* Cerebelo: folias horizontales con vermis central */
  let cerebelo = 0;
  for (let intento = 0; cerebelo < PUNTOS_CEREBELO && intento < PUNTOS_CEREBELO * 30; intento++) {
    const z = CEREBELO.z - CEREBELO.rz + azar() * 2 * CEREBELO.rz;
    const y = CEREBELO.y - CEREBELO.ry + azar() * 2 * CEREBELO.ry;
    const rz2 = ((z - CEREBELO.z) / CEREBELO.rz) ** 2 + ((y - CEREBELO.y) / CEREBELO.ry) ** 2;
    if (rz2 > 1) continue;
    const lado = azar() < 0.5 ? 1 : -1;
    const xm = 0.12 + (CEREBELO.ancho - 0.12) * Math.sqrt(Math.max(0, 1 - rz2));
    if (xm < 0.24) continue; // vermis central
    const folia = 0.45 + 0.55 * (0.5 + 0.5 * Math.sin((y - CEREBELO.y) * 24));
    agregar(lado * xm, y, z, 2, 3, folia);
    cerebelo++;
  }

  /* Tallo: cadena descendente bajo el cerebro */
  for (let n = 0; n < PUNTOS_TALLO; n++) {
    const t = n / (PUNTOS_TALLO - 1);
    agregar(0.05 * Math.sin(n * 1.9), -0.7 - 1.15 * t, -0.45 + 0.28 * t * t, 3, 4, 0.9);
  }

  return puntos;
}

/* Aristas: kNN cortos en superficie y cerebelo, cuerdas largas para los
   nodos internos (red neuronal interna visible) y cadena en el tallo.
   Cada arista se etiqueta con una región para sesgar las señales. */
function construirAristas(puntos: PuntoRed[]): {
  aristas: [number, number, number][]; // [i, j, interna?]
  porRegion: number[][]; // índices de arista por región (punto medio)
} {
  const aristas: [number, number, number][] = [];
  const porRegion: number[][] = [[], [], [], [], []];
  const vistos = new Set<number>();
  const enlazar = (i: number, j: number): void => {
    const clave = i < j ? i * 10000 + j : j * 10000 + i;
    if (vistos.has(clave)) return;
    vistos.add(clave);
    const interna = puntos[i].tipo === 1 || puntos[j].tipo === 1 ? 1 : 0;
    aristas.push(i < j ? [i, j, interna] : [j, i, interna]);
  };
  const vecinos = (i: number, tope: number, filtrarCerebelo: boolean): { j: number; d: number }[] => {
    const cand: { j: number; d: number }[] = [];
    for (let j = 0; j < puntos.length; j++) {
      if (j === i || puntos[j].tipo === 3) continue; // el tallo se enlaza por cadena
      if (filtrarCerebelo && (puntos[i].tipo === 2) !== (puntos[j].tipo === 2)) continue;
      const d = puntos[i].posicion.distanceTo(puntos[j].posicion);
      if (d <= tope) cand.push({ j, d });
    }
    cand.sort((a, b) => a.d - b.d);
    return cand;
  };
  /* Superficie y cerebelo: K vecinos cortos */
  for (let i = 0; i < puntos.length; i++) {
    const tipo = puntos[i].tipo;
    if (tipo === 1 || tipo === 3) continue;
    const cand = vecinos(i, tipo === 2 ? DIST_CER_ARISTA : DIST_SUP_ARISTA, true);
    for (let n = 0; n < Math.min(K_VECINOS, cand.length); n++) enlazar(i, cand[n].j);
  }
  /* Internos: cuerdas largas hacia sus vecinos */
  for (let i = 0; i < puntos.length; i++) {
    if (puntos[i].tipo !== 1) continue;
    const cand = vecinos(i, DIST_INT_ARISTA, false);
    for (let n = 0; n < Math.min(K_INTERNOS, cand.length); n++) enlazar(i, cand[n].j);
  }
  /* Tallo: cadena + enlace con el punto más cercano de la red */
  const tallos: number[] = [];
  puntos.forEach((p, i) => p.tipo === 3 && tallos.push(i));
  for (let n = 0; n < tallos.length - 1; n++) enlazar(tallos[n], tallos[n + 1]);
  for (const i of tallos) {
    const cand = vecinos(i, DIST_TALLO_ARISTA, false);
    if (cand.length) enlazar(i, cand[0].j);
  }
  /* Buckets por región (punto medio) para sesgar las señales */
  const mid = new THREE.Vector3();
  aristas.forEach(([a, b], e) => {
    mid.addVectors(puntos[a].posicion, puntos[b].posicion).multiplyScalar(0.5);
    let region: number;
    if (puntos[a].tipo === 3 && puntos[b].tipo === 3) region = 4;
    else if (puntos[a].tipo === 2 && puntos[b].tipo === 2) region = 3;
    else region = regionDe(mid.z);
    porRegion[region].push(e);
  });
  return { aristas, porRegion };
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

  /* ── Escena, niebla y cámara ── */
  const escena = new THREE.Scene();
  escena.background = new THREE.Color(COLOR_FONDO);
  escena.fog = new THREE.Fog(COLOR_FONDO, 7, 20);

  const camara = new THREE.PerspectiveCamera(55, 1, 0.1, 140);
  camara.position.set(0, 0.9, 9.6);

  /* ── Geometría del cerebro ── */
  const puntos = construirPuntos();
  const { aristas, porRegion } = construirAristas(puntos);

  /* Nodos: icosaedros instancados, color teal→ámbar por tono y fase */
  const geoNodo = new THREE.IcosahedronGeometry(0.09, 1);
  const matNodo = new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.95 });
  const nodos = new THREE.InstancedMesh(geoNodo, matNodo, puntos.length);
  nodos.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  const colorTeal = new THREE.Color(COLOR_ACENTO);
  const colorAmb = new THREE.Color(COLOR_AMBAR);
  const tmpMatriz = new THREE.Matrix4();
  const tmpColor = new THREE.Color();
  const cuaternion = new THREE.Quaternion();
  const vecEscala = new THREE.Vector3();
  for (let i = 0; i < puntos.length; i++) {
    const p = puntos[i];
    tmpMatriz.compose(p.posicion, cuaternion, vecEscala.set(1, 1, 1));
    nodos.setMatrixAt(i, tmpMatriz);
    const variacion = (Math.sin(p.fase * 2.1) + 1) / 2;
    tmpColor.lerpColors(colorTeal, colorAmb, p.tono * 0.5 + variacion * 0.25);
    nodos.setColorAt(i, tmpColor);
  }
  nodos.instanceMatrix.needsUpdate = true;
  if (nodos.instanceColor) nodos.instanceColor.needsUpdate = true;

  /* Aristas: un único LineSegments con colores por vértice.
     Superficie/cerebelo/tallo en teal, cuerdas internas en ámbar;
     el brillo de cada vértice sigue al de su nodo extremo. */
  const bufAristas = new Float32Array(aristas.length * 6);
  const tinteArista = new Float32Array(aristas.length * 6); // color base por vértice
  const bufColorArista = new Float32Array(aristas.length * 6); // modulado por fotograma
  const brilloNodo = new Float32Array(puntos.length); // brillo por nodo, reutilizado
  for (let i = 0; i < aristas.length; i++) {
    const [a, b, interna] = aristas[i];
    const pa = puntos[a].posicion;
    const pb = puntos[b].posicion;
    bufAristas.set([pa.x, pa.y, pa.z, pb.x, pb.y, pb.z], i * 6);
    tmpColor.set(interna ? COLOR_AMBAR : COLOR_ACENTO);
    for (let v = 0; v < 2; v++) {
      const off = i * 6 + v * 3;
      tinteArista[off] = tmpColor.r;
      tinteArista[off + 1] = tmpColor.g;
      tinteArista[off + 2] = tmpColor.b;
      bufColorArista[off] = tmpColor.r * PISO_BRILLO;
      bufColorArista[off + 1] = tmpColor.g * PISO_BRILLO;
      bufColorArista[off + 2] = tmpColor.b * PISO_BRILLO;
    }
  }
  const geoArista = new THREE.BufferGeometry();
  const attrPosArista = new THREE.BufferAttribute(bufAristas, 3);
  attrPosArista.setUsage(THREE.DynamicDrawUsage);
  geoArista.setAttribute('position', attrPosArista);
  const attrColorArista = new THREE.BufferAttribute(bufColorArista, 3);
  attrColorArista.setUsage(THREE.DynamicDrawUsage);
  geoArista.setAttribute('color', attrColorArista);
  const matArista = new THREE.LineBasicMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.3,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const mallaAristas = new THREE.LineSegments(geoArista, matArista);

  /* Señales viajeras: puntos que recorren aristas al azar */
  const senales: Senal[] = [];
  for (let s = 0; s < NUM_SENALES; s++) {
    senales.push({
      tramo: Math.floor(Math.random() * aristas.length),
      t: Math.random(),
      velocidad: 0.22 + Math.random() * 0.5,
    });
  }
  const bufSenal = new Float32Array(NUM_SENALES * 3);
  const bufColorSenal = new Float32Array(NUM_SENALES * 3);
  for (let s = 0; s < NUM_SENALES; s++) {
    tmpColor.set(Math.random() < 0.3 ? COLOR_AMBAR : COLOR_ACENTO);
    bufColorSenal.set([tmpColor.r, tmpColor.g, tmpColor.b], s * 3);
  }
  const geoSenal = new THREE.BufferGeometry();
  geoSenal.setAttribute('position', new THREE.BufferAttribute(bufSenal, 3));
  geoSenal.setAttribute('color', new THREE.BufferAttribute(bufColorSenal, 3));
  const matSenal = new THREE.PointsMaterial({
    size: 0.16,
    vertexColors: true,
    transparent: true,
    opacity: 0.9,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    sizeAttenuation: true,
  });
  const mallaSenal = new THREE.Points(geoSenal, matSenal);

  /* Grupo único para rotación global lenta */
  const red = new THREE.Group();
  red.add(nodos, mallaAristas, mallaSenal);
  escena.add(red);

  /* Posiciones vivas de cada nodo: base + desplazamiento regional por scroll */
  const posActual = puntos.map((p) => p.posicion.clone());

  /* La cámara se ancla de perfil (ver actualizarFotograma): un cerebro solo
     se reconoce de lado, así que ya no hay órbita completa. */
  const tmpVector = new THREE.Vector3();

  /* ── Post-proceso: bloom + salida ── */
  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(escena, camara));
  // Umbral alto: solo resplandece lo realmente activado, no todo el mapa
  const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.38, 0.42, 0.55);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  /* ── Estado interno ── */
  let progreso = 0; // valor suavizado que persigue al scroll (0..1)
  let objetivoProgreso = 0; // destino marcado por el scroll
  let punteroX = 0; // −1..1
  let punteroY = 0; // −1..1
  let activo = false; // bucle de animación en marcha
  let visible = true; // pestaña visible
  let tiempoAcumulado = 0; // reloj de la animación (segundos)
  let ultimoFotograma = 0; // performance.now() del último tick
  let idSolicitud = 0; // id de requestAnimationFrame

  /* Color base de un nodo: teal→ámbar según tono espacial y fase */
  function colorBaseNodo(p: PuntoRed, destino: THREE.Color): THREE.Color {
    const variacion = (Math.sin(p.fase * 2.1) + 1) / 2;
    return destino.lerpColors(colorTeal, colorAmb, p.tono * 0.5 + variacion * 0.25);
  }

  /* Un fotograma de animación: pulsa nodos, activa capas,
     hace viajar las señales y mueve la cámara. */
  function actualizarFotograma(dt: number) {
    tiempoAcumulado += dt;

    // El progreso persigue al objetivo con una inercia suave
    progreso += (objetivoProgreso - progreso) * Math.min(1, dt * 4);

    // Vaivén alrededor del perfil + inclinación guiada por el scroll:
    // la silueta nunca deja de leerse como cerebro, pero el conjunto se mueve
    red.rotation.y = Math.sin(tiempoAcumulado * 0.06) * 0.09 + progreso * 0.4;
    red.rotation.x = Math.sin(tiempoAcumulado * 0.11) * 0.04 - progreso * 0.16;
    red.rotation.z = Math.sin(tiempoAcumulado * 0.045) * 0.03 - progreso * 0.1;
    red.position.y = Math.sin(tiempoAcumulado * 0.08) * 0.06 - progreso * 0.22;

    /* Activación regional: el scroll enciende regiones anatómicas en secuencia
       (frontal → parietal → occipital → cerebelo → tallo), con solapes suaves */
    const activacionRegion = [0, 0, 0, 0, 0];
    let dominante = 0;
    for (let r = 0; r < 5; r++) {
      const d = progreso - CENTROS_ACTIVACION[r];
      activacionRegion[r] = Math.exp(-(d * d) / (2 * SIGMA_REGION * SIGMA_REGION));
      if (activacionRegion[r] > activacionRegion[dominante]) dominante = r;
    }

    for (let i = 0; i < puntos.length; i++) {
      const p = puntos[i];
      const act = activacionRegion[p.region];
      // La región activada se desplaza en su dirección anatómica
      const pa = posActual[i];
      pa.copy(p.posicion).addScaledVector(DIR_VECTOR[p.region], AMPL_MOVIMIENTO * act);
      // Pulso individual por fase + agrandamiento de la región activa
      const pulso = 1 + 0.22 * Math.sin(tiempoAcumulado * 2 + p.fase * 3);
      const escala = pulso * (1 + ESCALA_ACTIVADA * act);
      tmpMatriz.compose(pa, cuaternion, vecEscala.set(escala, escala, escala));
      nodos.setMatrixAt(i, tmpMatriz);
      // La región activa se realza; PISO_BRILLO evita que los nodos se pierdan.
      // El pliegue base oscurece los surcos incluso en reposo.
      const brillo = (PISO_BRILLO + AMPL_BRILLO * act) * (0.5 + 0.5 * p.brillo);
      brilloNodo[i] = brillo;
      colorBaseNodo(p, tmpColor).multiplyScalar(brillo);
      nodos.setColorAt(i, tmpColor);
    }
    nodos.instanceMatrix.needsUpdate = true;
    if (nodos.instanceColor) nodos.instanceColor.needsUpdate = true;

    // Las cuerdas siguen a sus nodos desplazados; el brillo sigue a los extremos
    for (let e = 0; e < aristas.length; e++) {
      const [a, b] = aristas[e];
      const off = e * 6;
      const pa = posActual[a];
      const pb = posActual[b];
      bufAristas[off] = pa.x;
      bufAristas[off + 1] = pa.y;
      bufAristas[off + 2] = pa.z;
      bufAristas[off + 3] = pb.x;
      bufAristas[off + 4] = pb.y;
      bufAristas[off + 5] = pb.z;
      const ba = brilloNodo[a];
      const bb = brilloNodo[b];
      bufColorArista[off] = tinteArista[off] * ba;
      bufColorArista[off + 1] = tinteArista[off + 1] * ba;
      bufColorArista[off + 2] = tinteArista[off + 2] * ba;
      bufColorArista[off + 3] = tinteArista[off + 3] * bb;
      bufColorArista[off + 4] = tinteArista[off + 4] * bb;
      bufColorArista[off + 5] = tinteArista[off + 5] * bb;
    }
    attrPosArista.needsUpdate = true;
    attrColorArista.needsUpdate = true;

    // Señales viajeras recorriendo aristas
    for (let s = 0; s < senales.length; s++) {
      const sen = senales[s];
      sen.t += dt * sen.velocidad;
      if (sen.t >= 1) {
        sen.t -= 1;
        // La mayoría de señales se disparan en la región activa del scroll
        const bucket = porRegion[dominante];
        sen.tramo =
          bucket.length > 0 && Math.random() < 0.65
            ? bucket[Math.floor(Math.random() * bucket.length)]
            : Math.floor(Math.random() * aristas.length);
      }
      const [a, b] = aristas[sen.tramo];
      tmpVector.lerpVectors(posActual[a], posActual[b], sen.t);
      bufSenal[s * 3] = tmpVector.x;
      bufSenal[s * 3 + 1] = tmpVector.y;
      bufSenal[s * 3 + 2] = tmpVector.z;
    }
    (geoSenal.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;

    // Cámara anclada de perfil: desliza suavemente a lo largo del eje largo
    // (frente → occipital) con una respiración lenta, sin abandonar el lado.
    const parallax = movimientoReducido ? 0 : 1;
    camara.position.set(
      6.6 + Math.sin(tiempoAcumulado * 0.07) * 0.45 + punteroX * 0.9 * parallax,
      0.55 - progreso * 0.3 + Math.sin(tiempoAcumulado * 0.05) * 0.22 - punteroY * 0.7 * parallax,
      1.7 - progreso * 2.6
    );
    camara.lookAt(0, -0.18 - progreso * 0.15, 0);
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
    if (movimientoReducido && activo) renderizarEstatico();
  }

  /* ── Liberación de recursos ── */
  function liberar() {
    detener();
    document.removeEventListener('visibilitychange', cambioVisibilidad);
    nodos.dispose();
    geoNodo.dispose();
    matNodo.dispose();
    geoArista.dispose();
    matArista.dispose();
    geoSenal.dispose();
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