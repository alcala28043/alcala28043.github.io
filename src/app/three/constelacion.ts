/* La constelación — motor 3D de kpucha.dev
   Cerebro estilizado en nodos y aristas que evoluciona con el scroll.
   Módulo puro (sin Angular); se carga de forma perezosa. */
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

/* Parámetros del cerebro (ver plan de diseño) */
const SEMIEJES_X = 1.35; // semieje x (ancho) de cada hemisferio
const SEMIEJES_Y = 1.08; // semieje y (alto)
const SEMIEJES_Z = 1.78; // semieje z (largo)
const ANCHO_FISURA = 0.3; // se omite la banda |x| < esto (fisura longitudinal)
const POR_HEMISFERIO = 140; // nodos por hemisferio
const PUNTOS_CEREBELO = 36;
const PUNTOS_TALLO = 12;
const COLOR_FONDO = 0x07080d;
const COLOR_ACENTO = '#46e8c2';
const COLOR_AMBAR = '#ffb054';
const NUM_SENALES = 90;
const K_VECINOS = 3; // vecinos más cercanos por nodo al trazar aristas
const DIST_MAX_ARISTA = 1.0; // tope de distancia para conectar
const PISO_BRILLO = 0.55; // los nodos nunca se apagan del todo
const SEMILLA = 20261228; // PRNG determinista: misma forma en cada carga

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

/* Pliegues: ruido senoidal multi-octava sobre la dirección esférica */
function pliegues(sx: number, sy: number, sz: number, escala: number): number {
  return (
    0.16 * Math.sin(3.1 * sx * escala + 1.7) * Math.sin(2.7 * sy * escala + 0.8) * Math.sin(3.9 * sz * escala + 2.3) +
    0.09 * Math.sin(6.3 * sy * escala + 1.1) * Math.sin(5.1 * sz * escala + 2.9) +
    0.05 * Math.sin(9.7 * sx * escala + 3.3 * sz) * Math.cos(8.3 * sy * escala - 2.1 * sz)
  );
}

/* Posiciones deterministas: hemisferios elipsoidales, cerebelo y tallo */
function construirPuntos(): PuntoRed[] {
  const puntos: PuntoRed[] = [];
  const azar = crearAzar(SEMILLA);
  let indice = 0;
  const agregar = (x: number, y: number, z: number): void => {
    puntos.push({
      posicion: new THREE.Vector3(x, y, z),
      tono: Math.min(1, Math.max(0, 0.5 + y / (2 * SEMIEJES_Y))),
      fase: (indice * 2.399963) % (Math.PI * 2), // razón áurea, variado
    });
    indice++;
  };

  /* Hemisferios: muestreo esférico con rechazo en la fisura */
  const minSx = ANCHO_FISURA / SEMIEJES_X;
  for (const lado of [1, -1]) {
    let colocados = 0;
    for (let intento = 0; colocados < POR_HEMISFERIO && intento < POR_HEMISFERIO * 40; intento++) {
      const cosT = azar() * 2 - 1;
      const sinT = Math.sqrt(1 - cosT * cosT);
      const phi = azar() * Math.PI * 2;
      const sx = sinT * Math.cos(phi);
      if (sx * lado <= 0 || Math.abs(sx) < minSx) continue;
      const sy = cosT;
      const sz = sinT * Math.sin(phi);
      const k = 1 + pliegues(sx, sy, sz, 1);
      agregar(SEMIEJES_X * sx * k, SEMIEJES_Y * sy * k, SEMIEJES_Z * sz * k);
      colocados++;
    }
  }

  /* Cerebelo: blob abajo-atrás con folias más finas */
  for (let n = 0; n < PUNTOS_CEREBELO; n++) {
    const cosT = azar() * 2 - 1;
    const sinT = Math.sqrt(1 - cosT * cosT);
    const phi = azar() * Math.PI * 2;
    const sx = sinT * Math.cos(phi);
    const sz = sinT * Math.sin(phi);
    const k = 1 + pliegues(sx, cosT, sz, 2.6) * 0.8;
    agregar(0.72 * sx * k, -0.78 + 0.4 * cosT * k, -1.05 + 0.52 * sz * k);
  }

  /* Tallo: curva de la base del cerebro hacia abajo-adelante */
  for (let n = 0; n < PUNTOS_TALLO; n++) {
    const t = n / (PUNTOS_TALLO - 1);
    agregar(0.05 * Math.sin(n * 2.4), -0.55 - 1.07 * t, -0.28 + 0.5 * t * t);
  }

  return puntos;
}

/* Aristas kNN: cada nodo conecta con sus K vecinos más cercanos */
function construirAristas(puntos: PuntoRed[]): [number, number][] {
  const aristas: [number, number][] = [];
  const vistos = new Set<number>();
  for (let i = 0; i < puntos.length; i++) {
    const candidatas: { j: number; d: number }[] = [];
    for (let j = 0; j < puntos.length; j++) {
      if (j === i) continue;
      const d = puntos[i].posicion.distanceTo(puntos[j].posicion);
      if (d <= DIST_MAX_ARISTA) candidatas.push({ j, d });
    }
    candidatas.sort((a, b) => a.d - b.d);
    for (let n = 0; n < Math.min(K_VECINOS, candidatas.length); n++) {
      const j = candidatas[n].j;
      const clave = i < j ? i * 10000 + j : j * 10000 + i;
      if (vistos.has(clave)) continue;
      vistos.add(clave);
      aristas.push(i < j ? [i, j] : [j, i]);
    }
  }
  return aristas;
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
  const aristas = construirAristas(puntos);

  /* Nodos: icosaedros instancados, color teal→ámbar por tono y fase */
  const geoNodo = new THREE.IcosahedronGeometry(0.16, 1);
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

  /* Aristas: un único LineSegments con aditivo sutil */
  const bufAristas = new Float32Array(aristas.length * 6);
  for (let i = 0; i < aristas.length; i++) {
    const [a, b] = aristas[i];
    const pa = puntos[a].posicion;
    const pb = puntos[b].posicion;
    bufAristas.set([pa.x, pa.y, pa.z, pb.x, pb.y, pb.z], i * 6);
  }
  const geoArista = new THREE.BufferGeometry();
  geoArista.setAttribute('position', new THREE.BufferAttribute(bufAristas, 3));
  const matArista = new THREE.LineBasicMaterial({
    color: COLOR_ACENTO,
    transparent: true,
    opacity: 0.1,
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
    size: 0.26,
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

  /* ── Órbita de la cámara alrededor del cerebro (guiada por scroll) ──
     Curva cerrada: el scroll recorre una órbita completa sin costuras. */
  const rutaCamara = new THREE.CatmullRomCurve3(
    [
      new THREE.Vector3(0, 0.9, 9.6), // frente, lejano (hero)
      new THREE.Vector3(4.6, 1.5, 5.8), // barrido a la derecha
      new THREE.Vector3(6.2, 0.2, -0.8), // perfil derecho, cerca
      new THREE.Vector3(3.2, -0.9, -5.8), // detrás-derecha
      new THREE.Vector3(-3.6, 0.6, -5.4), // detrás-izquierda
      new THREE.Vector3(-5.6, 1.3, 0.6), // perfil izquierdo
      new THREE.Vector3(-3.0, 0.4, 4.6), // cierre: frente-izquierda, más cerca
    ],
    true
  );
  const puntoRuta = new THREE.Vector3();
  const tmpVector = new THREE.Vector3();

  /* ── Post-proceso: bloom + salida ── */
  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(escena, camara));
  const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.9, 0.65, 0.2);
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

    // Rotación global muy lenta de la red
    red.rotation.y = tiempoAcumulado * 0.05;
    red.rotation.x = Math.sin(tiempoAcumulado * 0.11) * 0.08;

    // Onda de brillo viajera según el scroll (frente → fondo)
    const centroOnda = 1 - 2 * progreso;
    const largoOnda = SEMIEJES_Z * 1.3;

    for (let i = 0; i < puntos.length; i++) {
      const p = puntos[i];
      // Pulso individual por fase
      const pulso = 1 + 0.22 * Math.sin(tiempoAcumulado * 2 + p.fase * 3);
      tmpMatriz.compose(p.posicion, cuaternion, vecEscala.set(pulso, pulso, pulso));
      nodos.setMatrixAt(i, tmpMatriz);
      // La onda barre el cerebro; PISO_BRILLO evita que los nodos se pierdan
      const dOnda = p.posicion.z / largoOnda - centroOnda;
      const brillo = PISO_BRILLO + 0.95 * Math.exp(-dOnda * dOnda * 2.2);
      colorBaseNodo(p, tmpColor).multiplyScalar(brillo);
      nodos.setColorAt(i, tmpColor);
    }
    nodos.instanceMatrix.needsUpdate = true;
    if (nodos.instanceColor) nodos.instanceColor.needsUpdate = true;

    // Señales viajeras recorriendo aristas
    for (let s = 0; s < senales.length; s++) {
      const sen = senales[s];
      sen.t += dt * sen.velocidad;
      if (sen.t >= 1) {
        sen.t -= 1;
        sen.tramo = Math.floor(Math.random() * aristas.length);
      }
      const [a, b] = aristas[sen.tramo];
      tmpVector.lerpVectors(puntos[a].posicion, puntos[b].posicion, sen.t);
      bufSenal[s * 3] = tmpVector.x;
      bufSenal[s * 3 + 1] = tmpVector.y;
      bufSenal[s * 3 + 2] = tmpVector.z;
    }
    (geoSenal.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;

    // Cámara sobre la órbita, con parallax del puntero; mirada al cerebro
    rutaCamara.getPoint(progreso, puntoRuta);
    const parallax = movimientoReducido ? 0 : 1;
    camara.position.set(
      puntoRuta.x + punteroX * 1.1 * parallax,
      puntoRuta.y - punteroY * 0.8 * parallax,
      puntoRuta.z
    );
    camara.lookAt(0, -0.1, 0);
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