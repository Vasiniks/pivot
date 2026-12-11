import { useEffect, useMemo, useState } from 'react'
import { solveDuration, reconstructSession, type SolveSession } from '@pivot/solve-model'
import { bestAverage, bestSingle, currentAverage, meanOf, segmentCfop, tpsSummary } from '@pivot/analytics'
import { downloadForTraining, trainingSessions } from '../smartcube/exportTraining.ts'
import { deleteSession, exportSessions, importSessions, listSessions, storageEstimate, unfinishedRecordings } from '../storage/db.ts'
import { formatDate, formatTime, formatTps } from '../lib/format.ts'
import { navigate } from '../lib/router.ts'
import './HistoryScreen.css'

interface Row {
  s: SolveSession
  time: number | null
  turns: number
  tps: number | null
  xcross: boolean
}

export function HistoryScreen() {
  const [sessions, setSessions] = useState<SolveSession[] | null>(null)
  const [errors, setErrors] = useState<string[]>([])
  const [filter, setFilter] = useState<'all' | 'complete' | 'dnf'>('all')
  const [query, setQuery] = useState('')
  const [message, setMessage] = useState<string | null>(null)
  const [unfinished, setUnfinished] = useState(0)
  const [usage, setUsage] = useState<string | null>(null)

  const refresh = async () => {
    const r = await listSessions()
    setSessions(r.sessions)
    setErrors(r.errors)
    setUnfinished((await unfinishedRecordings()).length)
    const est = await storageEstimate()
    if (est?.usage != null) setUsage(`${(est.usage / 1e6).toFixed(1)} MB used of ${((est.quota ?? 0) / 1e9).toFixed(1)} GB available`)
  }
  useEffect(() => {
    void refresh()
  }, [])

  const rows: Row[] = useMemo(
    () =>
      (sessions ?? []).map((s) => {
        const t = tpsSummary(s)
        const seg = s.events.length ? segmentCfop(reconstructSession(s)) : null
        return { s, time: solveDuration(s), turns: t.turnCount, tps: t.tps, xcross: !!seg?.xcross }
      }),
    [sessions],
  )

  const results = rows.map((r) => r.time)
  const stats = [
    { label: 'Best', value: bestSingle(results) },
    { label: 'Ao5', value: currentAverage(results, 5), sub: bestAverage(results, 5) },
    { label: 'Ao12', value: currentAverage(results, 12), sub: bestAverage(results, 12) },
    { label: 'Mean', value: meanOf(results.filter((r) => r != null)) },
  ]

  const visible = rows
    .filter((r) => filter === 'all' || (filter === 'dnf' ? r.time == null : r.time != null))
    .filter((r) => !query || `${r.s.scramble.alg} ${r.s.notes} ${r.s.tags.join(' ')}`.toLowerCase().includes(query.toLowerCase()))
    .reverse()

  const doExport = async () => {
    const bundle = await exportSessions()
    const url = URL.createObjectURL(new Blob([JSON.stringify(bundle)], { type: 'application/json' }))
    const a = document.createElement('a')
    a.href = url
    a.download = `pivot-solves-${new Date().toISOString().slice(0, 10)}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  const doImport = async (file: File) => {
    try {
      const r = await importSessions(JSON.parse(await file.text()))
      setMessage(`Imported ${r.imported} solves.${r.skipped.length ? ` Skipped ${r.skipped.length}: ${r.skipped.join('; ')}` : ''}`)
      await refresh()
    } catch (e) {
      setMessage(`Import failed: ${(e as Error).message}`)
    }
  }

  if (!sessions) return <p className="history-msg t-dim">Loading solves…</p>

  return (
    <div className="history">
      <header className="history-head">
        <dl className="history-stats">
          {stats.map((s) => (
            <div key={s.label}>
              <dt>{s.label}</dt>
              <dd className="t-expanded">{s.value === undefined ? '—' : formatTime(s.value, 2)}</dd>
              {s.sub !== undefined && <dd className="t-dim history-sub">best {formatTime(s.sub, 2)}</dd>}
            </div>
          ))}
          <div><dt>Solves</dt><dd className="t-expanded">{rows.length}</dd></div>
        </dl>
        {rows.length > 1 && <TimeChart rows={rows} />}
      </header>

      <div className="history-tools">
        <div role="radiogroup" aria-label="Filter" className="history-filter">
          {(['all', 'complete', 'dnf'] as const).map((f) => (
            <button key={f} role="radio" aria-checked={filter === f} data-on={filter === f} className="btn btn-quiet" onClick={() => setFilter(f)}>
              {f === 'all' ? 'All' : f === 'complete' ? 'Solved' : 'DNF'}
            </button>
          ))}
        </div>
        <input className="history-search" type="search" placeholder="Search scrambles and notes" value={query} onChange={(e) => setQuery(e.target.value)} aria-label="Search" />
        <span className="history-spacer" />
        <button className="btn" onClick={doExport} disabled={!rows.length}>Export solves</button>
        <TrainingExport />
        <label className="btn">
          Import solves
          <input type="file" accept="application/json" hidden onChange={(e) => e.target.files?.[0] && doImport(e.target.files[0])} />
        </label>
      </div>
      {message && <p className="history-note">{message}</p>}
      {unfinished > 0 && <p className="history-note">{unfinished} interrupted recording{unfinished > 1 ? 's were' : ' was'} found. Recovered footage stays attached to its solve.</p>}
      {errors.length > 0 && <p className="history-note">{errors.length} stored solve(s) could not be read.</p>}

      {rows.length === 0 ? (
        <div className="history-empty">
          <p>No solves yet. Finished solves are saved in this browser automatically.</p>
          <button className="btn btn-primary" onClick={() => navigate('/solve')}>Start a solve</button>
        </div>
      ) : (
        <table className="history-table">
          <thead>
            <tr>
              <th scope="col">Time</th><th scope="col">Turns</th><th scope="col">TPS</th><th scope="col">Input</th>
              <th scope="col">Date</th><th scope="col"><span className="visually-hidden">Actions</span></th>
            </tr>
          </thead>
          <tbody>
            {visible.map((r) => (
              <tr key={r.s.id}>
                <th scope="row">
                  <a href={`#/replay/${r.s.id}`} className="t-expanded">{formatTime(r.time, 2)}</a>
                  {r.s.penalty === '+2' && <span className="t-dim"> +2</span>}
                  {r.xcross && <span className="t-dim"> x-cross</span>}
                </th>
                <td>{r.turns}</td>
                <td>{formatTps(r.tps)}</td>
                <td>{[r.s.video ? 'webcam' : null, r.s.events.some((e) => e.source === 'smartcube') ? 'smart cube' : null].filter(Boolean).join(', ') || 'keyboard'}</td>
                <td className="t-dim">{formatDate(r.s.createdAt)}</td>
                <td>
                  <button
                    className="btn btn-quiet"
                    onClick={async () => {
                      if (!window.confirm('Delete this solve and its footage from this browser?')) return
                      await deleteSession(r.s.id)
                      await refresh()
                    }}
                  >
                    Delete
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {usage && <p className="history-usage t-dim">Storage: {usage}</p>}
    </div>
  )
}

/** Solve times in order, with the rolling ao5. DNFs are marked on the baseline. */
function TimeChart({ rows }: { rows: Row[] }) {
  const W = 560
  const H = 110
  const times = rows.map((r) => r.time)
  const valid = times.filter((t): t is number => t != null)
  if (!valid.length) return null
  const max = Math.max(...valid) * 1.05
  const min = Math.min(...valid) * 0.95
  const x = (i: number) => 8 + (i / Math.max(1, rows.length - 1)) * (W - 16)
  const y = (t: number) => H - 14 - ((t - min) / Math.max(1, max - min)) * (H - 24)
  const ao5 = times.map((_, i) => (i >= 4 ? currentAverage(times.slice(0, i + 1), 5) : undefined))
  const ao5Path = ao5
    .map((a, i) => (a == null ? null : `${x(i)},${y(a)}`))
    .filter(Boolean)
    .join(' L')
  return (
    <figure className="history-chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Solve times over time with rolling average of 5">
        {times.map((t, i) => (t == null ? <text key={i} x={x(i)} y={H - 2} textAnchor="middle" className="history-dnf">×</text> : <circle key={i} cx={x(i)} cy={y(t)} r={2.5} className="history-dot" />))}
        {ao5Path && <path d={`M${ao5Path}`} className="history-ao5" />}
        <text x={W - 4} y={10} textAnchor="end" className="history-axis">{formatTime(max, 1)}</text>
        <text x={W - 4} y={H - 16} textAnchor="end" className="history-axis">{formatTime(min, 1)}</text>
      </svg>
      <figcaption className="t-dim">Each dot is a solve; the line is the rolling ao5.</figcaption>
    </figure>
  )
}

/** Downloads every smart-cube recording (video plus moves) for training the move reader. */
function TrainingExport() {
  const [count, setCount] = useState<number | null>(null)
  const [busy, setBusy] = useState(false)
  useEffect(() => {
    void trainingSessions().then((s) => setCount(s.length))
  }, [])
  if (!count) return null
  return (
    <button
      className="btn btn-quiet"
      disabled={busy}
      title="Saves each recording's video and a JSON of its measured moves. Then run scripts/ingest-smartcube.ts."
      onClick={async () => {
        setBusy(true)
        for (const s of await trainingSessions()) await downloadForTraining(s)
        setBusy(false)
      }}
    >
      {busy ? 'Downloading…' : `Download ${count} smart-cube ${count === 1 ? 'recording' : 'recordings'} for training`}
    </button>
  )
}
