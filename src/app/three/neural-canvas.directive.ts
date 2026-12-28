import { Directive, ElementRef, OnDestroy, OnInit, inject } from '@angular/core';
import { MotorNeuralService } from './neural-scene.service';

/**
 * Capa 3D de fondo: monta el motor en el <canvas> indicado y lo conecta
 * con scroll, puntero y tamaño de ventana. Si WebGL no está disponible,
 * el servicio lo desactiva y la página queda intacta.
 */
@Directive({
  selector: 'canvas[capaNeural]',
})
export class CapaNeuralDirective implements OnInit, OnDestroy {
  private readonly motor = inject(MotorNeuralService);
  private readonly canvas = inject<ElementRef<HTMLCanvasElement>>(ElementRef).nativeElement;
  private observador?: ResizeObserver;
  private destruido = false;

  ngOnInit(): void {
    // Lee prefers-reduced-motion una sola vez; el motor se adapta a él.
    const movimientoReducido = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    void this.motor.iniciar(this.canvas, { movimientoReducido }).then((activo) => {
      if (!activo || this.destruido) return;
      window.addEventListener('scroll', this.alHacerScroll, { passive: true });
      window.addEventListener('resize', this.alRedimensionar, { passive: true });
      window.addEventListener('pointermove', this.alMoverPuntero, { passive: true });
      this.observador = new ResizeObserver(() => this.alRedimensionar());
      this.observador.observe(this.canvas);
      this.alHacerScroll();
      this.alRedimensionar();
    });
  }

  ngOnDestroy(): void {
    this.destruido = true;
    window.removeEventListener('scroll', this.alHacerScroll);
    window.removeEventListener('resize', this.alRedimensionar);
    window.removeEventListener('pointermove', this.alMoverPuntero);
    this.observador?.disconnect();
    this.motor.liberar();
  }

  /** Posición del scroll como fracción [0..1] de la página recorrible. */
  private readonly alHacerScroll = () => {
    const total = document.documentElement.scrollHeight - window.innerHeight;
    this.motor.actualizarProgreso(total > 0 ? window.scrollY / total : 0);
  };

  /** Puntero normalizado a [-1..1] en ambos ejes (origen en el centro). */
  private readonly alMoverPuntero = (evento: PointerEvent) => {
    this.motor.actualizarPuntero(
      (evento.clientX / window.innerWidth) * 2 - 1,
      (evento.clientY / window.innerHeight) * 2 - 1,
    );
  };

  private readonly alRedimensionar = () => {
    this.motor.redimensionar(this.canvas.clientWidth, this.canvas.clientHeight);
  };
}
