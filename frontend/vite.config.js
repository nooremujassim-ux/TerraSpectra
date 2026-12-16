import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react()],

  build: {
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            {
              name: 'deck-core',
              test: /node_modules[\\/]@deck\.gl[\\/]core[\\/]/,
            },
            {
              name: 'deck-layers',
              test: /node_modules[\\/]@deck\.gl[\\/]layers[\\/]/,
            },
            {
              name: 'deck-react',
              test: /node_modules[\\/]@deck\.gl[\\/]react[\\/]/,
            },
            {
              name: 'luma',
              test: /node_modules[\\/](@luma\.gl|luma\.gl)[\\/]/,
            },
            {
              name: 'maps',
              test: /node_modules[\\/](mapbox-gl|react-map-gl)[\\/]/,
            },
            {
              name: 'react-vendor',
              test: /node_modules[\\/](react|react-dom|scheduler)[\\/]/,
            },
            {
              name: 'vendor',
              test: /node_modules[\\/]/,
            },
          ],
        },
      },
    },
  },
})