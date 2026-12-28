import { Injectable, signal } from '@angular/core';

/**
 * Servicio puente entre Angular y el motor 3D puro (constelacion.ts).
 *
 * - Carga el motor de forma perezosa (dynamic import) para que Three.js
 *   quede fuera del bundle inicial y no comprometa el presupuesto de `initial`.
 * - Si el navegador no soporta WebGL, el motor lanza; este servicio lo
 *   captura, expone `disponible = false` y la página sigue funcionando
 *   sin la capa 3D.
 *
 * El ciclo de vida lo coordina `neural-canvas.directive.ts`, que llama a
 * iniciar(), actualizarProgreso(), actualizarPuntero(), redimensionar()
 * y liberar().
 */
export type EstadoMotor = 'inactivo' | 'cargando' | 'activo' | 'no-disponible';

interface MotorInterno {
  arrancar(): void;
  detener(): void;
  actualizarProgreso(v: number): void;
  actualizarPuntero(x: number, y: number): void;
  redimensionar(w: number, h: number): void;
  liberar(): void;
}

@Injectable({ providedIn: 'root' })
export class MotorNeuralService {
  /** Estado observable para la vista (badge de rendimiento, tests, depuración). */
  readonly estado = signal<EstadoMotor>('inactivo');

  private motor: MotorInterno | null = null;
  private ultimaOpciones: { movimientoReducido?: boolean } = {};

  /**
   * Intenta montar el motor sobre un canvas. Devuelve false si el
   * navegador no puede mostrar 3D (WebGL ausente o fallo de carga);
   * en ese caso la capa queda desactivada sin romper la página.
   */
  async iniciar(canvas: HTMLCanvasElement, opciones: { movimientoReducido?: boolean } = {}): Promise<boolean> {
    if (this.motor) return true;
    this.ultimaOpciones = opciones;
    this.estado.set('cargando');
    try {
      // Import dinámico: Three.js solo se descarga si el canvas existe.
      const { crearMotor } = await import('./constelacion');
      this.motor = crearMotor(canvas, opciones);
      this.motor.arrancar();
      this.estado.set('activo');
      return true;
    } catch (error) {
      console.warn('Capa 3D desactivada:', error);
      this.motor = null;
      this.estado.set('no-disponible');
      return false;
    }
  }

  actualizarProgreso(v: number): void {
    this.motor?.actualizarProgreso(v);
  }

  actualizarPuntero(x: number, y: number): void {
    this.motor?.actualizarPuntero(x, y);
  }

  redimensionar(w: number, h: number): void {
    this.motor?.redimensionar(w, h);
  }

  /** Detiene el motor y libera recursos GPU. */
  liberar(): void {
    this.motor?.detener();
    this.motor?.liberar();
    this.motor = null;
    this.estado.set('inactivo');
  }
}
