import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Vite proxy: requests to /ask and /health in development are forwarded to
// the FastAPI server. This avoids CORS issues during local development.
// In production (Vercel) the VITE_API_URL env var points to the Render URL.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/ask':    'http://localhost:8000',
      '/health': 'http://localhost:8000',
    },
  },
})
