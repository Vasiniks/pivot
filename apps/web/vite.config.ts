import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  // onnxruntime-web loads its .wasm/.mjs files relative to itself; pre-bundling breaks that
  optimizeDeps: { exclude: ['onnxruntime-web'] },
})
