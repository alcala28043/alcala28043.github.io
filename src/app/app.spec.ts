import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { App } from './app';
import { MotorNeuralService } from './three/neural-scene.service';

describe('App', () => {
  beforeEach(async () => {
    // jsdom 28 no implementa matchMedia; la directiva lo llama de forma
    // síncrona en ngOnInit, así que lo stubereamos aquí (sin reduce).
    window.matchMedia = (query: string) =>
      ({
        matches: false,
        media: query,
        onchange: null,
        addListener: () => {},
        removeListener: () => {},
        addEventListener: () => {},
        removeEventListener: () => {},
        dispatchEvent: () => false,
      }) as unknown as MediaQueryList;

    await TestBed.configureTestingModule({
      imports: [App],
      providers: [
        provideRouter([]),
        // Mock del servicio 3D. `iniciar` resuelve `false` a propósito:
        // si resolviera `true`, la directiva construiría un ResizeObserver
        // que jsdom no implementa.
        {
          provide: MotorNeuralService,
          useValue: {
            iniciar: () => Promise.resolve(false),
            liberar: () => {},
          },
        },
      ],
    }).compileComponents();
  });

  it('crea la aplicación', () => {
    const fixture = TestBed.createComponent(App);
    expect(fixture.componentInstance).toBeTruthy();
  });

  it('renderiza el hero con el título principal', async () => {
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    const compiled = fixture.nativeElement as HTMLElement;
    // El título parte la frase con <em> y <br />; normalizamos espacios.
    const titulo = compiled.querySelector('h1')?.textContent ?? '';
    expect(titulo.replace(/\s+/g, ' ')).toContain('Construyo sistemas que evolucionan');
  });

  it('incluye la capa 3D y los anclajes de navegación', async () => {
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('canvas[capaNeural]')).toBeTruthy();
    expect(compiled.querySelector('#inicio')).toBeTruthy();
    expect(compiled.querySelector('#sobre-mi')).toBeTruthy();
    expect(compiled.querySelector('#proyectos')).toBeTruthy();
    expect(compiled.querySelector('#blog')).toBeTruthy();
  });
});
