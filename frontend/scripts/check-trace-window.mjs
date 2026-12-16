import assert from "node:assert/strict";
import test from "node:test";

import {
  traceWindowBounds,
  visibleAnnotations,
  visibleEvents,
} from "../src/lib/traceWindow.ts";

test("non-zero start view gets absolute end bound", () => {
  // 5 s view from 30 s at 100 displayed Hz, 501 samples.
  const bounds = traceWindowBounds(30, 100, 501);
  assert.equal(bounds.viewStart, 30);
  assert.ok(Math.abs(bounds.viewEnd - 35) < 1e-9);
  assert.notEqual(bounds.viewEnd, 65);
});

test("zero start view is unchanged", () => {
  const bounds = traceWindowBounds(0, 200, 2001);
  assert.equal(bounds.viewStart, 0);
  assert.ok(Math.abs(bounds.viewEnd - 10) < 1e-9);
});

test("empty view has zero width", () => {
  assert.deepEqual(traceWindowBounds(12, 100, 0), {
    viewStart: 12,
    viewEnd: 12,
  });
});

test("events filter against the absolute view bounds", () => {
  const events = [
    { start_time: 12, end_time: 14 },
    { start_time: 32, end_time: 33 },
    { start_time: 28, end_time: 31 },
    { start_time: 40, end_time: 42 },
  ];
  const bounds = traceWindowBounds(30, 100, 501);
  const visible = visibleEvents(events, bounds.viewStart, bounds.viewEnd);
  assert.deepEqual(
    visible.map((event) => event.start_time),
    [32, 28],
  );
});

test("annotations filter against the absolute view bounds", () => {
  const annotations = [
    { onset: 10, end: 11 },
    { onset: 31, end: 32 },
    { onset: 40, end: 41 },
  ];
  const bounds = traceWindowBounds(30, 100, 501);
  const visible = visibleAnnotations(annotations, bounds.viewStart, bounds.viewEnd);
  assert.deepEqual(
    visible.map((item) => item.onset),
    [31],
  );
});
