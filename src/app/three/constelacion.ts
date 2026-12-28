/* La constelación — motor 3D de kpucha.dev
   Red neuronal estilizada que evoluciona con el scroll.
   Módulo puro (sin Angular); se carga de forma perezosa. */
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

/* Parámetros de la red (ver plan de diseño) */
const CAPAS = [4, 6, 8, 6, 3];
const SEPARACION_Z = 9;
const RADIO_BASE = 3.1;
const COLOR_FONDO = 0x07080d;
const COLOR_ACENTO = '#46e8c2';
const COLOR_AMBAR = '#ffb054';
const NUM_SENALES = 90;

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
  capa: number;
  fase: number;
}

interface Senal {
  tramo: number;
  t: number;
  velocidad: number;
}

/* Posiciones deterministas de los nodos por capa */
function construirPuntos(): { puntos: PuntoRed[]; porCapa: number[][] } {
  const puntos: PuntoRed[] = [];
  const porCapa: number[][] = [];
  let i = 0;
  for (let c = 0; c < CAPAS.length; c++) {
    const z = (c - (CAPAS.length - 1) / 2) * SEPARACION_Z;
    const indices: number[] = [];
    for (let k = 0; k < CAPAS[c]; k++) {
      const angulo = (k / CAPAS[c]) * Math.PI * 2 + c * 0.7;
      puntos.push({
        posicion: new THREE.Vector3(
          Math.cos(angulo) * RADIO_BASE,
          Math.sin(angulo) * RADIO_BASE,
          z
        ),
        capa: c,
        fase: (i * 2.399963) % (Math.PI * 2), // razón áurea, variado
      });
      indices.push(i);
      i++;
    }
    porCapa.push(indices);
  }
  return { puntos, porCapa };
}

/* Aristas bipartitas completas entre capas consecutivas */
function construirAristas(porCapa: number[][]): [number, number][] {
  const aristas: [number, number][] = [];
  for (let c = 0; c < porCapa.length - 1; c++) {
    for (const a of porCapa[c]) {
      for (const b of porCapa[c + 1]) {
        aristas.push([a, b]);
      }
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
  escena.fog = new THREE.Fog(COLOR_FONDO, 18, 58);

  const camara = new THREE.PerspectiveCamera(55, 1, 0.1, 140);
  camara.position.set(0, 1.4, 30);

  /* ── Geometría de la red ── */
  const { puntos, porCapa } = construirPuntos();
  const aristas = construirAristas(porCapa);
  const totalCapas = CAPAS.length;

  /* Nodos: icosaedros instancados, color teal→ámbar por capa y fase */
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
    const tCapa = p.capa / (totalCapas - 1);
    const variacion = (Math.sin(p.fase * 2.1) + 1) / 2;
    tmpColor.lerpColors(colorTeal, colorAmb, tCapa * 0.55 + variacion * 0.25);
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
    opacity: 0.14,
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

  /* ── Ruta de la cámara a través de la red (guiada por scroll) ── */
  const rutaCamara = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 1.8, 36),
    new THREE.Vector3(2.6, 1.0, 24),
    new THREE.Vector3(-2.4, 0.2, 10),
    new THREE.Vector3(2.0, -0.8, -4),
    new THREE.Vector3(-1.4, 0.6, -18),
    new THREE.Vector3(0, 1.4, -30),
  ]);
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
  const puntoMirada = new THREE.Vector3();

  /* Color base de un nodo: teal→ámbar según capa y fase */
  function colorBaseNodo(p: PuntoRed, destino: THREE.Color): THREE.Color {
    const tCapa = p.capa / (totalCapas - 1);
    const variacion = (Math.sin(p.fase * 2.1) + 1) / 2;
    return destino.lerpColors(colorTeal, colorAmb, tCapa * 0.55 + variacion * 0.25);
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

    // Capa enfocada según el progreso; los nodos cercanos se iluminan
    const capaEnfoque = progreso * (totalCapas - 1);

    for (let i = 0; i < puntos.length; i++) {
      const p = puntos[i];
      // Pulso individual por fase
      const pulso = 1 + 0.22 * Math.sin(tiempoAcumulado * 2 + p.fase * 3);
      tmpMatriz.compose(p.posicion, cuaternion, vecEscala.set(pulso, pulso, pulso));
      nodos.setMatrixAt(i, tmpMatriz);
      // Activación de capa: los nodos cerca del foco Brillan más
      const dCapa = p.capa - capaEnfoque;
      const brillo = 0.5 + 0.9 * Math.exp(-dCapa * dCapa * 0.8);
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

    // Cámara sobre la ruta, con parallax del puntero
    rutaCamara.getPoint(progreso, puntoRuta);
    const parallax = movimientoReducido ? 0 : 1;
    camara.position.set(
      puntoRuta.x + punteroX * 1.6 * parallax,
      puntoRuta.y - punteroY * 1.1 * parallax,
      puntoRuta.z
    );
    rutaCamara.getPoint(Math.min(1, progreso + 0.08), puntoMirada);
    camara.lookAt(puntoMirada.x * 0.35, puntoMirada.y * 0.35, puntoRuta.z - 14);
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