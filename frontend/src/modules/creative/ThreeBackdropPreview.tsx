import { useEffect, useRef, useState } from "react";
import * as THREE from "three";

interface ThreeBackdropPreviewProps {
  mood: string;
  paletteHex?: string[];
}

export function ThreeBackdropPreview({ mood, paletteHex = [] }: ThreeBackdropPreviewProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [webglReady, setWebglReady] = useState(true);

  const primaryHex = paletteHex[0] || "#f59e0b";
  const accentHex = paletteHex[1] || "#38bdf8";

  useEffect(() => {
    const container = hostRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer | null = null;
    let rafId = 0;

    try {
      const width = 220;
      const height = 110;
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
      renderer.setSize(width, height);

      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
      camera.position.z = 3.2;

      const count = 48;
      const positions = new Float32Array(count * 3);
      for (let i = 0; i < count; i += 1) {
        positions[i * 3] = (Math.sin(i * 1.7) * 1.6);
        positions[i * 3 + 1] = (Math.cos(i * 2.3) * 0.9);
        positions[i * 3 + 2] = (Math.sin(i * 0.9) * 0.6);
      }

      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      const material = new THREE.PointsMaterial({
        color: new THREE.Color(primaryHex),
        size: 0.08,
        transparent: true,
        opacity: 0.85,
      });
      const particles = new THREE.Points(geometry, material);
      scene.add(particles);

      container.innerHTML = "";
      container.appendChild(renderer.domElement);
      setWebglReady(true);

      const tick = () => {
        particles.rotation.y += 0.008;
        particles.rotation.x += 0.003;
        renderer?.render(scene, camera);
        rafId = window.requestAnimationFrame(tick);
      };
      tick();

      return () => {
        window.cancelAnimationFrame(rafId);
        geometry.dispose();
        material.dispose();
        renderer?.dispose();
      };
    } catch {
      setWebglReady(false);
      return undefined;
    }
  }, [primaryHex, mood]);

  return (
    <div className="three-preview-box" data-testid="three-backdrop-preview">
      <div
        ref={hostRef}
        className="three-canvas-host"
        style={{
          background: `radial-gradient(circle at 30% 30%, ${primaryHex}33, ${accentHex}22 60%, #0f172a)`,
        }}
      >
        {!webglReady && (
          <span className="subtitle-sm">Three.js Backdrop ({mood})</span>
        )}
      </div>
      <div className="palette-strip">
        {(paletteHex.length > 0 ? paletteHex : [primaryHex, accentHex]).map((hex, i) => (
          <span key={`${hex}_${i}`} className="palette-chip" title={hex}>
            <i style={{ backgroundColor: hex }} />
            {hex}
          </span>
        ))}
      </div>
    </div>
  );
}
