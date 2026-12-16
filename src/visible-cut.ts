import type { SessionEntry } from "@code-yeongyu/senpi";

export type UnsafeCut = "missing-visible-message" | "split-tool-pair";

/** Walk the projected suffix, not just adjacent raw entries: parallel calls
 * can have intervening messages or metadata before their matching results. */
export function visibleCut(entries: readonly SessionEntry[], start: number): number | UnsafeCut {
  if (start < 0) return "missing-visible-message";
  let first = -1;
  const pending = new Set<string>();
  for (let i = start; i < entries.length; i++) {
    const entry = entries[i];
    if (entry.type !== "message") continue;
    const message = entry.message;
    if (message.role === "toolResult") {
      if (!pending.delete(message.toolCallId)) return "split-tool-pair";
    } else if (message.role === "assistant" || message.role === "user") {
      if (first < 0) first = i;
      if (message.role !== "assistant") continue;
      for (const block of message.content) {
        if (block.type !== "toolCall") continue;
        if (pending.has(block.id) || block.incomplete) return "split-tool-pair";
        pending.add(block.id);
      }
    }
  }
  if (pending.size) return "split-tool-pair";
  return first < 0 ? "missing-visible-message" : first;
}
