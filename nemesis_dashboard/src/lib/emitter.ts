/** A tiny typed event source, shared by the live link and the demo one. */
export class Emitter<Events> {
  private listeners = new Map<keyof Events, Set<(data: never) => void>>();

  /** Subscribe; returns the unsubscribe function. */
  on<K extends keyof Events>(event: K, listener: (data: Events[K]) => void): () => void {
    let set = this.listeners.get(event);
    if (!set) this.listeners.set(event, (set = new Set()));
    set.add(listener as (data: never) => void);
    return () => {
      set.delete(listener as (data: never) => void);
    };
  }

  protected emit<K extends keyof Events>(event: K, data: Events[K]) {
    for (const listener of this.listeners.get(event) ?? []) (listener as (data: Events[K]) => void)(data);
  }
}
