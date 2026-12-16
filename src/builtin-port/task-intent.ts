/**
 * Verbatim port of the builtin compaction task-intent derivation.
 *
 * Source: Senpi 2026.12.13, dist/bundle/chunks/chunk-B5WEUWZO.js.
 *
 * Logic is unchanged; only TypeScript types were added. The builtin reads the
 * derived intent back from compaction entries whose details schema is
 * `senpi.compaction.summary.v1`; todo 7 writes the same schema.
 */

export const TASK_INTENT_SOURCE_SHA256 =
  "c84dca8825b7a04cf04767aac638cfc165978dfa902e533b8602028f9d2c5f09";

/** The result of splitting a summarizer response into intent and summary. */
export interface ExtractedTaskIntent {
  taskIntent?: string;
  summaryText: string;
}

/** A well-formed open/close tag pair, with its half-open text bounds. */
interface TextBlock {
  start: number;
  end: number;
  inner: string;
}

const TASK_INTENT_OPEN = "<task-intent>";
const TASK_INTENT_CLOSE = "</task-intent>";
const SUMMARY_OPEN = "<summary>";
const SUMMARY_CLOSE = "</summary>";
const TASK_INTENT_BYTE_CAP = 4096;
const REMOTE_SCHEMA = "senpi.compaction.openai-remote.v1";
const SUMMARY_SCHEMA = "senpi.compaction.summary.v1";
export function extractTaskIntent(responseText: string): ExtractedTaskIntent {
    let taskIntent: string | undefined;
    let remaining = responseText;
    while (true) {
        const block = findWellFormedBlock(remaining, TASK_INTENT_OPEN, TASK_INTENT_CLOSE);
        if (!block)
            break;
        if (taskIntent === undefined)
            taskIntent = capUtf8Bytes(block.inner.trim(), TASK_INTENT_BYTE_CAP);
        remaining = `${remaining.slice(0, block.start)}${remaining.slice(block.end)}`;
    }
    const summaryBlocks = collectWellFormedBlocks(remaining, SUMMARY_OPEN, SUMMARY_CLOSE);
    const summaryText = summaryBlocks.length > 0
        ? summaryBlocks
            .map((block) => block.inner.trim())
            .join("\n")
            .trim()
        : remaining.trim();
    return summaryText
        ? { ...(taskIntent === undefined ? {} : { taskIntent }), summaryText }
        : { ...(taskIntent === undefined ? {} : { taskIntent }), summaryText: "" };
}
export function sanitizeTaskIntent(text: string): string {
    return text.split(TASK_INTENT_CLOSE).join("[/task-intent]");
}
export function resolveInheritedTaskIntent(
    branchEntries: readonly unknown[],
): string | undefined {
    for (let index = branchEntries.length - 1; index >= 0; index -= 1) {
        const rawEntry: unknown = branchEntries[index];
        if (!rawEntry || typeof rawEntry !== "object" || Array.isArray(rawEntry))
            continue;
        const entry = rawEntry as Record<string, unknown>;
        const details = entry.details;
        if (!details || typeof details !== "object" || Array.isArray(details))
            continue;
        const typedDetails = details as Record<string, unknown>;
        const schema = typeof typedDetails.schema === "string" ? typedDetails.schema : entry.schema;
        if (schema === REMOTE_SCHEMA || schema !== SUMMARY_SCHEMA)
            continue;
        const taskIntent = typedDetails.taskIntent;
        if (typeof taskIntent !== "string")
            continue;
        const trimmed = taskIntent.trim();
        if (!trimmed)
            continue;
        return capUtf8Bytes(trimmed, TASK_INTENT_BYTE_CAP);
    }
    return undefined;
}
function findWellFormedBlock(
    text: string,
    openTag: string,
    closeTag: string,
): TextBlock | undefined {
    const start = text.indexOf(openTag);
    if (start < 0)
        return undefined;
    const end = text.indexOf(closeTag, start + openTag.length);
    if (end < 0)
        return undefined;
    return { start, end: end + closeTag.length, inner: text.slice(start + openTag.length, end) };
}
function collectWellFormedBlocks(
    text: string,
    openTag: string,
    closeTag: string,
): TextBlock[] {
    const blocks = [];
    let searchFrom = 0;
    while (searchFrom < text.length) {
        const start = text.indexOf(openTag, searchFrom);
        if (start < 0)
            break;
        const end = text.indexOf(closeTag, start + openTag.length);
        if (end < 0)
            break;
        blocks.push({ start, end: end + closeTag.length, inner: text.slice(start + openTag.length, end) });
        searchFrom = end + closeTag.length;
    }
    return blocks;
}
export function capUtf8Bytes(text: string, maxBytes: number): string {
    let bytes = 0;
    let end = 0;
    for (const char of text) {
        const size = Buffer.byteLength(char, "utf8");
        if (bytes + size > maxBytes)
            break;
        bytes += size;
        end += char.length;
    }
    return text.slice(0, end).trim();
}
