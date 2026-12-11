import type { ReactNode } from 'react'
import { CubeContext } from './cubeContext.ts'
import { useSmartCube } from './useSmartCube.ts'

/* One smart-cube connection for the whole app: connect once, every screen uses it. */
export function SmartCubeProvider({ children }: { children: ReactNode }) {
  const cube = useSmartCube()
  return <CubeContext.Provider value={cube}>{children}</CubeContext.Provider>
}
