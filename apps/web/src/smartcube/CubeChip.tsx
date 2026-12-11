import { useEffect, useRef, useState } from 'react'
import { isSolved } from '@pivot/cube-engine'
import { useCube } from './cubeContext.ts'
import { SmartCubePanel } from './SmartCubePanel.tsx'
import './smartcube.css'

/** Header control: the smart cube's connection at a glance, with the full panel in a popover. */
export function CubeChip() {
  const smart = useCube()
  const { link, live, battery } = smart
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  // prompts that need the user (the cube's address, a failed connection) open the panel
  const needsYou = link.status === 'needs-address' || link.status === 'error'
  const shown = open || needsYou

  useEffect(() => {
    if (!shown) return
    const onDown = (e: PointerEvent) => {
      if (!needsYou && box.current && !box.current.contains(e.target as Node)) setOpen(false)
    }
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && !needsYou && setOpen(false)
    window.addEventListener('pointerdown', onDown)
    window.addEventListener('keydown', onKey)
    return () => {
      window.removeEventListener('pointerdown', onDown)
      window.removeEventListener('keydown', onKey)
    }
  }, [shown, needsYou])

  const label =
    link.status === 'connected'
      ? live ? (isSolved(live.state) ? 'Solved' : 'Scrambled') : 'Connected'
      : link.status === 'connecting' ? 'Connecting…'
      : link.status === 'needs-address' ? 'Needs address'
      : link.status === 'error' ? 'Not connected'
      : 'Connect cube'

  return (
    <div className="cube-chip" ref={box}>
      <button
        className="cube-chip-button"
        data-state={link.status}
        aria-expanded={shown}
        onClick={(e) => {
          // let go of focus, so Space keeps starting inspection instead of pressing this button
          e.currentTarget.blur()
          if (link.status === 'off') void smart.connect()
          else setOpen((o) => !o)
        }}
      >
        <span className="cube-chip-dot" aria-hidden />
        {link.status === 'connected' && <span className="cube-chip-name">{link.cube.name}</span>}
        <span>{label}</span>
        {link.status === 'connected' && battery != null && battery <= 20 && <span className="cube-chip-low">{battery}%</span>}
      </button>
      {shown && (
        <div className="cube-chip-pop" role="dialog" aria-label="Smart cube">
          <SmartCubePanel smart={smart} />
        </div>
      )}
    </div>
  )
}
