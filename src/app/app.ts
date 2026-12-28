import { Component } from '@angular/core';
import { CapaNeuralDirective } from './three/neural-canvas.directive';

@Component({
  selector: 'app-root',
  imports: [CapaNeuralDirective],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App {
  protected readonly ano = new Date().getFullYear();
}
