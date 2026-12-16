import { randomUUID } from "node:crypto";
import { linkSync, mkdirSync, unlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { ExtensionAPI, ExtensionContext } from "@code-yeongyu/senpi";
import type { JobPhase } from "./job";
import { BODY_WARNING_BYTES, pressureReason, SessionPressure } from "./pressure";

/** Publish a complete file without replacing another producer's receipt. */
function publish(dir: string, sessionId: string, payload: string) {
  mkdirSync(dir, { recursive: true });
  const temp = join(dir, `${randomUUID()}.tmp`);
  writeFileSync(temp, payload, { flag: "wx", mode: 0o600 });
  try {
    linkSync(temp, join(dir, `${sessionId}.json`));
  } catch (error) {
    if (!(error instanceof Error && "code" in error && error.code === "EEXIST")) throw error;
  } finally {
    unlinkSync(temp);
  }
}

export function createRotation(pi: ExtensionAPI, now: () => number, root?: string) {
  const children = new Set<string>();
  const tools = new Set<string>();
  let tracker = new SessionPressure();
  let generation = 0;
  let warned = false;
  let pending = false;
  let published = false;

  // Subscribe before session_start: senpi-task publishes an initial snapshot
  // during its own start handler, then deltas per source (also omo-dag).
  const unsubscribe = pi.events.on("wake_source_state", data => {
    if (!data || typeof data !== "object" || !("kind" in data) || data.kind !== "children" ||
        !("source" in data) || typeof data.source !== "string") return;
    if ("activeCount" in data && data.activeCount === 0) children.delete(data.source);
    else children.add(data.source);
  });
  const busy = () => children.size > 0 || tools.size > 0;
  function observe(ctx: ExtensionContext, phase?: JobPhase) {
    if (published) return;
    try {
      const file = ctx.sessionManager.getSessionFile?.();
      if (!file) return;
      const counts = tracker.scan(file);
      if (!counts) return;
      if (generation !== counts.generation) {
        generation = counts.generation;
        warned = pending = false;
      }
      const reason = pressureReason(counts, pi.sessionKind);
      if (!reason) return;
      const sessionId = ctx.sessionManager.getSessionId();
      if (!/^[\w-]+$/.test(sessionId)) return;
      const report = (level: "PRESSURE_WARN" | "ROTATION_PENDING") => {
        pi.events.emit(level, { sessionId, ...counts, reason });
        if (ctx.hasUI) ctx.ui.notify(`${level}: ${counts.bytes} bytes, ${counts.lines} lines, ${counts.children} children`, "warning");
      };
      if (!warned && pi.sessionKind === "interactive" && counts.bytes >= BODY_WARNING_BYTES) {
        warned = true;
        report("PRESSURE_WARN");
      }
      if (reason === "warn") return;
      if (!pending) {
        pending = true;
        report("ROTATION_PENDING");
      }
      // A turn_end has no phase and can never publish. The final checks and
      // publication are synchronous so no other handler can interleave.
      if (phase === undefined || phase === "GENERATING" || phase === "APPLYING" ||
          busy() || !ctx.isIdle() || ctx.hasPendingMessages() || ctx.isCompacting?.() !== false) return;
      publish(join(root ?? ctx.agentDir, "state", "rotation-handoff"), sessionId,
        JSON.stringify({ v: 1, sessionId, ...counts, atMs: now(), reason }));
      published = true;
    } catch (error) {
      if (!(error instanceof Error)) throw error;
      if ("code" in error && error.code === "ENOENT" && !pending) return;
      pi.events.emit("rotation_error", { code: "code" in error ? error.code : error.name });
    }
  }
  return {
    busy,
    observe,
    tools,
    reset() {
      tracker = new SessionPressure();
      children.clear();
      tools.clear();
      generation = 0;
      published = false;
    },
    unsubscribe,
  };
}
