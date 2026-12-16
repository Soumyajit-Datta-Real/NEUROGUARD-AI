export type TraceEventWindow = {
  start_time: number;
  end_time: number;
};

export type TraceAnnotationWindow = {
  onset: number;
  end: number;
};

/**
 * Absolute time bounds of the displayed trace. Sample i is at
 * startSeconds + i / sampleRate, so the last sample is one step before
 * startSeconds + sampleCount / sampleRate.
 */
export function traceWindowBounds(
  startSeconds: number,
  sampleRate: number,
  sampleCount: number,
): { viewStart: number; viewEnd: number } {
  const viewStart = startSeconds;
  const viewEnd =
    sampleCount > 0 && sampleRate > 0
      ? startSeconds + (sampleCount - 1) / sampleRate
      : startSeconds;
  return { viewStart, viewEnd };
}

export function visibleEvents<T extends TraceEventWindow>(
  events: T[],
  viewStart: number,
  viewEnd: number,
): T[] {
  return events.filter(
    (event) => event.end_time >= viewStart && event.start_time <= viewEnd,
  );
}

export function visibleAnnotations<T extends TraceAnnotationWindow>(
  annotations: T[],
  viewStart: number,
  viewEnd: number,
): T[] {
  return annotations.filter(
    (annotation) =>
      annotation.onset >= viewStart && annotation.onset <= viewEnd,
  );
}
