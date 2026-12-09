/**
 * WCA-style averages. A time is milliseconds, or null for DNF.
 * Average of N (N >= 5): drop the best and worst ceil(5% of N) results
 * (1 each for ao5/ao12), mean the rest. DNFs count as worst; if more DNFs
 * than can be dropped, the average is DNF (null).
 */
export type Result = number | null

export function averageOf(results: readonly Result[]): Result | undefined {
  const n = results.length
  if (n < 3) return undefined
  const trim = n < 5 ? 0 : Math.ceil(n * 0.05)
  const sorted = [...results].sort((a, b) => (a === null ? 1 : b === null ? -1 : a - b))
  const kept = sorted.slice(trim, n - trim)
  if (kept.some((r) => r === null)) return null
  return (kept as number[]).reduce((a, b) => a + b, 0) / kept.length
}

/** Mean of all results; DNF if any DNF. */
export function meanOf(results: readonly Result[]): Result | undefined {
  if (!results.length) return undefined
  if (results.some((r) => r === null)) return null
  return (results as number[]).reduce((a, b) => a + b, 0) / results.length
}

/** Average of the most recent `n` results (results are oldest-first). */
export function currentAverage(results: readonly Result[], n: number): Result | undefined {
  return results.length < n ? undefined : averageOf(results.slice(-n))
}

/** Best rolling average of `n` over the history. */
export function bestAverage(results: readonly Result[], n: number): number | undefined {
  let best: number | undefined
  for (let i = 0; i + n <= results.length; i++) {
    const a = averageOf(results.slice(i, i + n))
    if (a != null && (best === undefined || a < best)) best = a
  }
  return best
}

export function bestSingle(results: readonly Result[]): number | undefined {
  const valid = results.filter((r): r is number => r !== null)
  return valid.length ? Math.min(...valid) : undefined
}
