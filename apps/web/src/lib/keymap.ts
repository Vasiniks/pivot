import type { Move } from '@pivot/cube-engine'

/**
 * Keyboard move input, using the widely known csTimer virtual-cube layout so
 * existing keyboard solvers feel at home. Each key is one physical action.
 */
const M = (family: Move['family'], amount: Move['amount'] = 1): Move => ({ family, amount })

export const KEYMAP: Record<string, Move> = {
  j: M('U'), f: M('U', -1),
  s: M('D'), l: M('D', -1),
  i: M('R'), k: M('R', -1),
  d: M('L'), e: M('L', -1),
  h: M('F'), g: M('F', -1),
  w: M('B'), o: M('B', -1),
  u: M('Rw'), m: M('Rw', -1),
  v: M('Lw'), r: M('Lw', -1),
  t: M('x'), y: M('x'), b: M('x', -1), n: M('x', -1),
  ';': M('y'), a: M('y', -1),
  p: M('z'), q: M('z', -1),
  '5': M('M'), '6': M('M'), x: M('M', -1), '.': M('M', -1),
  '2': M('Dw'), '9': M('Dw', -1),
  z: M('Dw'), '/': M('Dw', -1),
}

export const KEY_GROUPS: { label: string; keys: string[] }[] = [
  { label: 'U', keys: ['j', 'f'] },
  { label: 'R', keys: ['i', 'k'] },
  { label: 'F', keys: ['h', 'g'] },
  { label: 'L', keys: ['d', 'e'] },
  { label: 'D', keys: ['s', 'l'] },
  { label: 'B', keys: ['w', 'o'] },
  { label: 'r', keys: ['u', 'm'] },
  { label: 'M', keys: ['5', 'x'] },
  { label: 'x', keys: ['t', 'b'] },
  { label: 'y', keys: [';', 'a'] },
  { label: 'z', keys: ['p', 'q'] },
]

/** True when a key event is aimed at a text field or control that should keep the key. */
export function isTypingTarget(target: EventTarget | null, selector = 'input, textarea, select, button'): boolean {
  return target instanceof Element && target.closest(selector) !== null
}
