import { expect, spyOn, test } from "bun:test";
import fs from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { SessionPressure, pressureReason } from "../src/pressure";

const MiB = 1024 * 1024;
const empty = { bytes: 0, lines: 0, children: 0 };

test("body safeguards switch exactly at each threshold", () => {
  for (const [key, limit, before, at] of [
    ["bytes", 20 * MiB, undefined, "warn"],
    ["bytes", 25 * MiB, "warn", "bytes"],
    ["lines", 10_000, undefined, "lines"],
    ["children", 64, undefined, "children"],
  ] as const) {
    expect(pressureReason({ ...empty, [key]: limit - 1 }, "interactive")).toBe(before);
    expect(pressureReason({ ...empty, [key]: limit }, "interactive")).toBe(at);
  }
});

test("worker overrides use 64 MiB and 25,000 lines", () => {
  for (const [key, limit] of [["bytes", 64 * MiB], ["lines", 25_000]] as const) {
    expect(pressureReason({ ...empty, [key]: limit - 1 }, "worker")).toBeUndefined();
    expect(pressureReason({ ...empty, [key]: limit }, "worker")).toBe(key);
  }
});

test("t90: appending across a task ID reads only the delta, not the 25 MiB prefix", () => {
  const root = fs.mkdtempSync(join(tmpdir(), "t90-"));
  const path = join(root, "t90.jsonl");
  const tracker = new SessionPressure();
  const reads = spyOn(fs, "readSync");
  try {
    const ids = Array.from({ length: 247 }, (_, i) => `"st_${i.toString(16).padStart(8, "0")}"\n`).join("");
    fs.writeFileSync(path, ids + '"' + "x".repeat(25 * MiB - ids.length - 5) + " st_");
    expect(tracker.scan(path)).toMatchObject({ bytes: 25 * MiB, lines: 247, children: 247 });
    const delta = '000000ab 한글 st_abcdef01"\n';
    fs.appendFileSync(path, delta);
    reads.mockClear();
    expect(tracker.scan(path)).toMatchObject({ lines: 248, children: 248 });
    expect(reads.mock.calls.map(call => call.slice(3))).toEqual([[Buffer.byteLength(delta), 25 * MiB]]);
    reads.mockClear();
    tracker.scan(path);
    expect(reads.mock.calls).toHaveLength(0);
    fs.writeFileSync(path, '"st_12345678"\n');
    expect(tracker.scan(path)).toMatchObject({ generation: 2, lines: 1, children: 1 });
    fs.renameSync(path, join(root, "previous"));
    fs.writeFileSync(path, '"no children here"\n');
    expect(tracker.scan(path)).toMatchObject({ generation: 3, lines: 1, children: 0 });
  } finally {
    reads.mockRestore();
    fs.rmSync(root, { recursive: true, force: true });
  }
});
