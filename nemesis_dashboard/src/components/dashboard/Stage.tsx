// The dashboard is drawn for 1920×1080 and scaled to the window, so nothing
// ever overflows. A window of another shape gets a taller or wider stage (the
// live feed and the tall panels take up the room), not black bars.
import { ReactNode, useEffect, useState } from 'react';

const WIDTH = 1920;
const HEIGHT = 1080;

function fit() {
  const scale = Math.min(window.innerWidth / WIDTH, window.innerHeight / HEIGHT) || 1;
  return { scale, width: window.innerWidth / scale, height: window.innerHeight / scale };
}

export function Stage({ children }: { children: ReactNode }) {
  const [stage, setStage] = useState(fit);
  useEffect(() => {
    const onResize = () => setStage(fit());
    onResize();
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);
  return (
    <main className="stage" style={{ width: stage.width, height: stage.height, transform: `scale(${stage.scale})` }}>
      {children}
    </main>
  );
}
