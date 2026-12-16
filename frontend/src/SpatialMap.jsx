
import { DeckGL } from '@deck.gl/react'
import {
  COORDINATE_SYSTEM,
  OrthographicView,
} from '@deck.gl/core'
import { ScatterplotLayer } from '@deck.gl/layers'

const initialViewState = {
  longitude: 0,
  latitude: 0,
  target: [32, 32, 0],
  zoom: 3.2,
  minZoom: 1,
  maxZoom: 8,
  pitch: 0,
  bearing: 0,
}

function SpatialMap({
  filteredPixels,
  showHealthy,
  showStressed,
  dataMode,
}) {
  const layers = [
    new ScatterplotLayer({
      id: 'hyperspectral-pixels',
      data: filteredPixels,
      coordinateSystem: COORDINATE_SYSTEM.CARTESIAN,
      getPosition: (pixel) => pixel.position,
      getRadius: 0.42,
      radiusUnits: 'common',
      radiusMinPixels: 2,
      radiusMaxPixels: 8,
      getFillColor: (pixel) =>
        pixel.stressed
          ? [239, 91, 91, 230]
          : [64, 190, 137, 220],
      stroked: false,
      pickable: true,
      autoHighlight: true,
      highlightColor: [255, 255, 255, 180],
      updateTriggers: {
        getFillColor: [showHealthy, showStressed, dataMode],
      },
    }),
  ]

  return (
    <DeckGL
      views={new OrthographicView()}
      initialViewState={initialViewState}
      controller={true}
      layers={layers}
      getTooltip={({ object }) => {
        if (!object) return null

        const details = [
          `${object.stressed ? 'Stressed' : 'Healthy'} pixel`,
          `Position: ${object.position.join(', ')}`,
        ]

        if (dataMode === 'predictions') {
          details.push(
            `Stressed probability: ${(object.stressed_probability * 100).toFixed(2)}%`
          )
        } else {
          details.push(`Mean spectral value: ${object.value}`)
        }

        return {
          text: details.join('\n'),
        }
      }}
    />
  )
}

export default SpatialMap
