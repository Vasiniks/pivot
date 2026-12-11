import { createContext, useContext } from 'react'
import type { useSmartCube } from './useSmartCube.ts'

export type SmartCubeHandle = ReturnType<typeof useSmartCube>

export const CubeContext = createContext<SmartCubeHandle | null>(null)

/** The app's one smart-cube connection (see SmartCubeProvider). */
export function useCube(): SmartCubeHandle {
  const c = useContext(CubeContext)
  if (!c) throw new Error('useCube outside SmartCubeProvider')
  return c
}
