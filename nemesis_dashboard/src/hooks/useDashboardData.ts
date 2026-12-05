import { useState, useEffect, useCallback } from 'react';
import { link } from '@/lib/link';
import { DashboardState, EMPTY_STATE } from '@/types/dashboard';

export const useDashboardData = () => {
  const [data, setData] = useState<DashboardState>(EMPTY_STATE);
  const [isConnected, setIsConnected] = useState(false);

  // Dashboard numbers from the backend (at most 10 a second, only when changed)
  useEffect(() => {
    setIsConnected(link.connected);
    const offs = [
      link.on('open', () => setIsConnected(true)),
      // Numbers from before the link dropped would read as current ones
      link.on('close', () => {
        setIsConnected(false);
        setData(EMPTY_STATE);
      }),
      link.on('state', (newData) => setData((prev) => ({ ...prev, ...newData }))),
    ];
    return () => offs.forEach((off) => off());
  }, []);

  // Manual override: asks for the state the button shows (not a toggle), so a
  // repeated message cannot flip it back. The backend publishes it on
  // /nemesis/override and echoes it in the next state message.
  const manual = !!data.override;
  const handleOverride = useCallback(() => {
    link.send({ type: 'override', manual: !manual });
  }, [manual]);

  return { data, handleOverride, isConnected };
};
