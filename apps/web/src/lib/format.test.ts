import { expect, it } from 'vitest'
import { formatTime } from './format.ts'

it('formats solve times', () => {
  expect(formatTime(12384)).toBe('12.384')
  expect(formatTime(62384)).toBe('1:02.384')
  expect(formatTime(null)).toBe('DNF')
  expect(formatTime(5000, 2)).toBe('5.00')
})
