/**
 * Source preparation for early compaction, built only from public senpi
 * pieces.
 *
 * `prepareCompaction` is not exported (SENPI/dist/index.d.ts), so this module
 * reconstructs the same analysis input from:
 *
 *   - `buildSessionProjection` -- the canonical, compaction-aware and
 *     context-edit-aware context,
 *   - `findCutPoint` -- the builtin's keep-recent cut algorithm,
 *   - `estimateTokens` -- the builtin's token measure,
 *   - `computeEffectiveKeepRecentTokens` from `./policy.ts`.
 *
 * The projection is flattened into analysis-only session entries (never
 * persisted) so `findCutPoint` sees the same context-visible messages, the
 * same metadata gaps, and the same tool-result tails the builtin's projected
 * cut point sees. A split turn is not summarized separately here: the whole
 * removed prefix (history + turn prefix) is returned as `spanMessages`, which
 * matches how the builtin feeds `messagesToSummarize` and
 * `turnPrefixMessages` to one summarization call.
 */
import {
  buildSessionProjection,
  calculateContextTokens,
  estimateTokens,
  findCutPoint,
  type SessionEntry,
  type SessionProjection,
} from "@code-yeongyu/senpi";
import {
  dropFailedAssistantTurns,
  getCurrentSystemMessage,
  type Usage,
} from "@earendil-works/pi-ai";
import { computeEffectiveKeepRecentTokens } from "./policy";
import {
  extractVerbatimManifest,
  isValidPlainManifest,
  mergeVerbatimManifests,
  verifyVerbatimManifest,
  type RawMessage,
  type VerbatimManifest,
} from "./verbatim-manifest";

type SessionMessageEntry = Extract<SessionEntry, { type: "message" }>;

/** Compaction settings consumed here. Other settings are irrelevant to the cut. */
export interface PrepareSettings {
  keepRecentTokens: number;
  reserveTokens: number;
}

export interface PrepareSourceInput {
  /** `ctx.sessionManager.getBranch()`. */
  branchEntries: readonly SessionEntry[];
  /** The session model's context window. */
  contextWindow: number;
  /** The builtin threshold ratio for this window (from `./policy.ts`). */
  thresholdRatio: number;
  settings: PrepareSettings;
}

/**
 * The source snapshot a summarization job renders. `spanMessages` is the
 * entire removed prefix in projection order, including a split turn's prefix.
 */
export interface PreparedSource {
  previousSummary?: string;
  /** Prior verified manifest (or literals recovered from `previousSummary`) for multi-compaction continuity. */
  previousManifest?: VerbatimManifest;
  /** Set when a prior sealed manifest failed integrity verification and fell back to summary text extraction. */
  previousManifestRejected?: boolean;
  /** Number of prior compaction entries seen on the branch (span index for manifest sealing). */
  compactionSpanIndex?: number;
  spanMessages: SessionMessageEntry["message"][];
  firstKeptEntryId: string;
  tokensBefore: number;
  firstSpanEntryId: string;
  lastSpanEntryId: string;
  isSplitTurn: boolean;
  keepRecentEff: number;
}

function assistantUsage(message: SessionMessageEntry["message"]): Usage | undefined {
  if (message.role !== "assistant") return undefined;
  if (message.stopReason === "aborted" || message.stopReason === "error") return undefined;
  const usage = (message as { usage?: Usage }).usage;
  if (!usage) return undefined;
  return calculateContextTokens(usage) > 0 ? usage : undefined;
}

/**
 * Port of the builtin `estimateProjectedContextTokens`: trust the newest
 * assistant usage unless an edit or compaction happened after it, otherwise
 * estimate the projected messages (excluding failed assistant turns).
 */
function estimateProjectedContextTokens(
  projection: SessionProjection,
  branchEntries: readonly SessionEntry[],
): number {
  const messages = projection.messages;
  const counted = new Set(dropFailedAssistantTurns(messages));

  let lastUsageIndex = -1;
  let usage: Usage | undefined;
  for (let i = messages.length - 1; i >= 0; i--) {
    if (!counted.has(messages[i])) continue;
    const found = assistantUsage(messages[i] as SessionMessageEntry["message"]);
    if (found) {
      usage = found;
      lastUsageIndex = i;
      break;
    }
  }

  if (usage) {
    let projectedMessageIndex = 0;
    let usageEntryId: string | undefined;
    for (const entry of projection.entries) {
      const nextMessageIndex = projectedMessageIndex + entry.messages.length;
      if (lastUsageIndex < nextMessageIndex) {
        usageEntryId = entry.sourceEntry.id;
        break;
      }
      projectedMessageIndex = nextMessageIndex;
    }

    const usageEntryIndex = usageEntryId
      ? branchEntries.findIndex((entry) => entry.id === usageEntryId)
      : -1;
    let latestInvalidatingEntryIndex = -1;
    for (let i = branchEntries.length - 1; i >= 0; i--) {
      const entry = branchEntries[i];
      if (entry.type === "context_edit" || entry.type === "compaction") {
        latestInvalidatingEntryIndex = i;
        break;
      }
    }

    if (usageEntryIndex > latestInvalidatingEntryIndex) {
      let trailingTokens = 0;
      for (let i = lastUsageIndex + 1; i < messages.length; i++) {
        if (counted.has(messages[i])) trailingTokens += estimateTokens(messages[i]);
      }
      return calculateContextTokens(usage) + trailingTokens;
    }
  }

  const system = getCurrentSystemMessage(
    messages as unknown as Parameters<typeof getCurrentSystemMessage>[0],
  );
  let tokens = system ? estimateTokens(system as unknown as Parameters<typeof estimateTokens>[0]) : 0;
  for (const message of counted) {
    if (message.role !== "system") tokens += estimateTokens(message);
  }
  return tokens;
}

/**
 * Flatten the canonical projection into analysis-only entries.
 *
 * Every non-compaction projected entry keeps its source identity. Entries that
 * contribute no model message (metadata, or a message omitted by a
 * `context_edit`) become context-invisible placeholders, so `findCutPoint`
 * skips over them exactly like the builtin's projected cut walk. The previous
 * compaction is excluded: the builtin starts its cut after it and passes its
 * summary separately.
 */
function buildAnalysisEntries(projection: SessionProjection): SessionEntry[] {
  const entries: SessionEntry[] = [];
  for (const projected of projection.entries) {
    const sourceEntry = projected.sourceEntry;
    if (sourceEntry.type === "compaction") continue;

    if (projected.messages.length === 0) {
      entries.push({
        id: sourceEntry.id,
        parentId: sourceEntry.parentId,
        timestamp: sourceEntry.timestamp,
        type: "custom",
        customType: "piomo.early-compaction.projected-empty",
      });
      continue;
    }

    for (const message of projected.messages) {
      entries.push({ ...sourceEntry, type: "message", message } as SessionEntry);
    }
  }
  return entries;
}

function isSpanMessageEntry(entry: SessionEntry): entry is SessionMessageEntry {
  return entry.type === "message" && entry.message.role !== "system";
}

// Public findCutPoint does not account for the original user message that
// senpi pins across compactions. Charge it once, without splitting a newer
// turn solely to make room for it (findCutPointWithPinnedBrief).
function cutWithBrief(entries: SessionEntry[], projection: SessionProjection, budget: number) {
  const cut = findCutPoint(entries, 0, entries.length, budget);
  const holder = projection.entries.find(({ sourceEntry, messages }) =>
    messages.some(message => message.role === "user") &&
    ((sourceEntry.type === "compaction" && sourceEntry.firstUserMessage) ||
      (sourceEntry.type === "message" && sourceEntry.message.role === "user")),
  )?.sourceEntry;
  const brief = holder?.type === "compaction" ? holder.firstUserMessage?.message :
    holder?.type === "message" ? holder.message : undefined;
  if (!brief) return cut;
  const cost = estimateTokens(brief);
  const index = entries.findIndex(entry => entry.id === holder?.id);
  const inside = index >= cut.firstKeptEntryIndex;
  if (inside && cost < budget) return cut;
  const start = inside ? index + 1 : 0;
  if (inside && !entries.slice(start).some(entry =>
    isSpanMessageEntry(entry) && entry.message.role !== "toolResult" && entry.message.role !== "configurationUpdate",
  )) return cut;
  const charged = findCutPoint(entries, start, entries.length, Math.max(0, budget - cost));
  const newest = entries.findLastIndex(entry => isSpanMessageEntry(entry) &&
    ["user", "bashExecution", "custom", "branchSummary", "compactionSummary"].includes(entry.message.role));
  if (!inside && cut.firstKeptEntryIndex >= newest) {
    return charged.firstKeptEntryIndex > cut.firstKeptEntryIndex ? cut : charged;
  }
  return newest >= start && charged.firstKeptEntryIndex > newest
    ? { firstKeptEntryIndex: newest, isSplitTurn: false }
    : charged;
}

/**
 * Prepare the summarization source from the branch.
 *
 * Returns `null` when nothing would be summarized (an empty span), including a
 * branch that ends at its own compaction.
 */
export function prepareSource(input: PrepareSourceInput): PreparedSource | null {
  const { branchEntries, contextWindow, thresholdRatio, settings } = input;
  const keepRecentEff = computeEffectiveKeepRecentTokens(
    settings.keepRecentTokens,
    contextWindow,
    thresholdRatio,
  );

  const projection = buildSessionProjection([...branchEntries]);
  const analysisEntries = buildAnalysisEntries(projection);
  if (analysisEntries.length === 0) return null;

  const cut = cutWithBrief(analysisEntries, projection, keepRecentEff);
  const firstKeptEntry = analysisEntries[cut.firstKeptEntryIndex];
  if (!firstKeptEntry) return null;

  const spanEntries = analysisEntries.slice(0, cut.firstKeptEntryIndex);
  const spanEntryMessages = spanEntries.filter(isSpanMessageEntry);
  const spanMessages = spanEntryMessages.map((entry) => entry.message);
  if (spanMessages.length === 0) return null;

  const previousCompaction = projection.entries.find(
    (entry) => entry.sourceEntry.type === "compaction" && entry.messages.length > 0,
  )?.sourceEntry;
  const previousSummary =
    previousCompaction?.type === "compaction" ? previousCompaction.summary : undefined;

  let previousManifest: VerbatimManifest | undefined;
  let previousManifestRejected = false;
  if (previousCompaction?.type === "compaction") {
    const details = (previousCompaction as { details?: Record<string, unknown> }).details;
    const sealed = details && typeof details === "object" ? details.verbatimManifestSealed : undefined;
    const plain = details && typeof details === "object" ? details.verbatimManifest : undefined;
    if (sealed !== undefined) {
      const checked = verifyVerbatimManifest(sealed);
      if (checked.ok) {
        previousManifest = checked.manifest;
      } else {
        previousManifestRejected = true;
      }
    } else if (isValidPlainManifest(plain)) {
      previousManifest = plain;
    }
    if (previousSummary) {
      const fromSummary = extractVerbatimManifest([{ summary: previousSummary }] as readonly RawMessage[]);
      previousManifest = previousManifest
        ? mergeVerbatimManifests(previousManifest, fromSummary)
        : fromSummary;
    }
  }

  const compactionSpanIndex = branchEntries.filter((entry) => entry.type === "compaction").length;

  return {
    previousSummary,
    ...(previousManifest ? { previousManifest } : {}),
    ...(previousManifestRejected ? { previousManifestRejected } : {}),
    compactionSpanIndex,
    spanMessages,
    firstKeptEntryId: firstKeptEntry.id,
    tokensBefore: estimateProjectedContextTokens(projection, branchEntries),
    firstSpanEntryId: spanEntryMessages[0].id,
    lastSpanEntryId: spanEntryMessages[spanEntryMessages.length - 1].id,
    // The public helper checks turn start after walking back over metadata.
    // The projected cut uses the first visible message after that gap.
    isSplitTurn: cut.isSplitTurn && analysisEntries.slice(cut.firstKeptEntryIndex)
      .find(isSpanMessageEntry)?.message.role === "assistant",
    keepRecentEff,
  };
}
