declare module 'cubejs' {
  export default class Cube {
    constructor()
    move(alg: string): Cube
    asString(): string
    solve(maxDepth?: number): string
    static fromString(facelets: string): Cube
    static random(): Cube
    static inverse(alg: string): string
    static initSolver(): void
  }
}
