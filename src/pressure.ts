import fs from "node:fs";
import type { ExtensionAPI } from "@code-yeongyu/senpi";

const MiB = 1024 * 1024;
export const BODY_WARNING_BYTES = 20 * MiB;
type Counts = { readonly bytes: number; readonly lines: number; readonly children: number };

// Rotation safeguards, not an estimate of heap usage.
export function pressureReason(count: Counts, kind: ExtensionAPI["sessionKind"]) {
  const worker = kind === "worker";
  if (count.bytes >= (worker ? 64 : 25) * MiB) return "bytes";
  if (count.lines >= (worker ? 25_000 : 10_000)) return "lines";
  if (count.children >= 64) return "children";
  if (!worker && count.bytes >= BODY_WARNING_BYTES) return "warn";
  return undefined;
}

/** One append cursor per session. Do not retain transcript lines, even partial ones. */
export class SessionPressure {
  #identity = "";
  #generation = 0;
  #bytes = 0;
  #lines = 0;
  #carry = "";
  readonly #children = new Set<string>();

  scan(path: string) {
    const fd = fs.openSync(path, "r");
    try {
      const stat = fs.fstatSync(fd, { bigint: true });
      const identity = `${path}:${stat.dev}:${stat.ino}:${stat.birthtimeNs}`;
      const size = Number(stat.size);
      if (identity !== this.#identity || size < this.#bytes) {
        this.#identity = identity;
        this.#generation++;
        this.#bytes = this.#lines = 0;
        this.#children.clear();
        this.#carry = "";
      }
      if (size > this.#bytes) {
        const chunk = Buffer.allocUnsafe(Math.min(size - this.#bytes, 128 * 1024));
        while (this.#bytes < size) {
          const length = Math.min(chunk.length, size - this.#bytes);
          const n = fs.readSync(fd, chunk, 0, length, this.#bytes);
          if (!n) return undefined; // concurrent truncation; retry on the next observation
          this.#consume(chunk.toString("latin1", 0, n));
          this.#bytes += n;
        }
      }
      return { generation: this.#generation, bytes: this.#bytes, lines: this.#lines, children: this.#children.size };
    } finally {
      fs.closeSync(fd);
    }
  }

  #consume(delta: string) {
    for (let i = delta.indexOf("\n"); i !== -1; i = delta.indexOf("\n", i + 1)) this.#lines++;
    // IDs and separators are ASCII. Carry only a bounded unfinished token across reads;
    // a trailing word character also preserves the leading word-boundary test.
    const text = this.#carry + delta;
    for (const match of text.matchAll(/\bst_[\w-]{1,128}(?=[^\w-])/g)) this.#children.add(match[0]);
    this.#carry = text.slice(-132).match(/\bst_[\w-]{0,128}$|\bst?$|\w$/)?.[0] ?? "";
  }
}
