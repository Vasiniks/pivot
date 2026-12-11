import { SolveScreen } from './screens/SolveScreen.tsx'
import { HistoryScreen } from './screens/HistoryScreen.tsx'
import { ReplayScreen } from './screens/ReplayScreen.tsx'
import { CameraScreen } from './screens/CameraScreen.tsx'
import { AnalyseScreen } from './screens/AnalyseScreen.tsx'
import { useRoute } from './lib/router.ts'
import { SmartCubeProvider } from './smartcube/SmartCubeContext.tsx'
import { CubeChip } from './smartcube/CubeChip.tsx'
import './App.css'

const NAV = [
  { path: 'solve', label: 'Solve' },
  { path: 'camera', label: 'Camera' },
  { path: 'analyse', label: 'Analyse video' },
  { path: 'history', label: 'History' },
]

export function App() {
  const [route = 'solve', param] = useRoute()
  const active = route === 'replay' ? 'history' : route
  return (
    <SmartCubeProvider>
    <div className="app">
      <header className="app-bar">
        <a href="#/solve" className="app-mark t-expanded" aria-label="PIVOT home">PIVOT</a>
        <nav aria-label="Main">
          {NAV.map((n) => (
            <a key={n.path} href={`#/${n.path}`} aria-current={active === n.path ? 'page' : undefined}>
              {n.label}
            </a>
          ))}
        </nav>
        <CubeChip />
      </header>
      <main className="app-main">
        {route === 'history' ? (
          <HistoryScreen />
        ) : route === 'replay' && param ? (
          <ReplayScreen id={param} />
        ) : route === 'camera' ? (
          <CameraScreen />
        ) : route === 'analyse' ? (
          <AnalyseScreen />
        ) : (
          <SolveScreen />
        )}
      </main>
    </div>
    </SmartCubeProvider>
  )
}
