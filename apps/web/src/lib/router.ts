import { useSyncExternalStore } from 'react'

/** Minimal hash router: static hosting friendly, no server rewrites needed. */
export function navigate(path: string) {
  window.location.hash = path
}

const subscribe = (cb: () => void) => {
  window.addEventListener('hashchange', cb)
  return () => window.removeEventListener('hashchange', cb)
}

export function useRoute(): string[] {
  const hash = useSyncExternalStore(subscribe, () => window.location.hash)
  return hash.replace(/^#\/?/, '').split('/').filter(Boolean)
}
