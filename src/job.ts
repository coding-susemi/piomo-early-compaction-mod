/**
 * Early-compaction job state machine.
 *
 * One session owns at most one job:
 *
 *   EMPTY -> GENERATING -> READY -> APPLYING -> EMPTY
 *
 * Generation never blocks an event handler: `turn_end`/`agent_settled` launch
 * it with `void`. Apply sites call `applyCompaction` with the warm anchor and
 * the revision read synchronously at the call, never with a signal (AS:6127).
 *
 * Every continuation and timer callback carries the generation token it was
 * created under and is fenced by `retired`; a throw inside one is reduced to a
 * metrics event so a reload cannot take the process down.
 */
import { createHash } from "node:crypto";
import { calculateContextTokens, estimateTokens } from "@code-yeongyu/senpi";
import type {
  CompactionResult,
  CompactionSettings,
  SessionEntry,
} from "@code-yeongyu/senpi";
import {
  anchorMatches,
  createWarmAnchorSnapshot,
  fingerprint,
  type WarmAnchorSnapshot,
} from "./anchor";
import {
  GOAL_CACHE_WARMUP_ENTRY_TYPE,
  type CacheModelLike,
  type CacheRequestLike,
} from "./cache-state";
import { summaryTokens } from "./constants";
import {
  countNotesBlocks,
  generateCompaction,
  isLocalBaseUrl,
  type EarlyCompactionDetails,
  type GenerateContext,
  type GenerateOutcome,
} from "./generate";
import type { GateResult } from "./gate";
import type {
  DiscardReason,
  MetricsEventName,
  MetricsFieldsFor,
  MetricsWriter,
  OverrideState,
} from "./metrics";
import {
  applyDecision,
  computeEffectiveThreshold,
  nextCooldownMs,
  nextJobKind,
  shouldStartJob,
  type ApplyRoute,
  type ApplySite,
  type CacheState,
  type CompactionMode,
  type JobKind,
  type LastYield,
  type PolicyConfig,
  type RunEndState,
} from "./policy";
import {
  estimateConservativeBranchTokens,
  estimateConservativeMessageTokens,
  estimateConservativePayloadTokens,
  prepareSource,
  validateWarmCut,
  type PrepareSourceInput,
  type PreparedSource,
} from "./prepare";
import type { SurfaceFailureReason, VisibleSurface } from "./surface";

/** The four observable phases; APPLYING is entered synchronously. */
export type JobPhase = "EMPTY" | "GENERATING" | "READY" | "APPLYING";

/** The parts of the per-session configuration the job machine reads. */
export interface JobConfig {
  mode: CompactionMode;
  manifest?: boolean;
  manifestMaxChars?: number;
  policy: PolicyConfig;
}

/** Metrics surface accepted by the job machine (a `MetricsWriter` fits). */
export type JobMetricsWriter = Pick<MetricsWriter, "write" | "close">;

/** Timer handle; Node's handle carries `unref`, test fakes need not. */
export interface JobTimerHandle {
  unref?: () => void;
}

export interface JobTimers {
  setInterval(callback: () => void, ms: number): JobTimerHandle;
  clearInterval(handle: JobTimerHandle): void;
  setTimeout(callback: () => void, ms: number): JobTimerHandle;
  clearTimeout(handle: JobTimerHandle): void;
}

const SYSTEM_TIMERS: JobTimers = {
  setInterval(callback, ms) {
    const handle = setInterval(callback, ms) as unknown as JobTimerHandle;
    handle.unref?.();
    return handle;
  },
  clearInterval(handle) {
    clearInterval(handle as unknown as ReturnType<typeof setInterval>);
  },
  setTimeout(callback, ms) {
    const handle = setTimeout(callback, ms) as unknown as JobTimerHandle;
    handle.unref?.();
    return handle;
  },
  clearTimeout(handle) {
    clearTimeout(handle as unknown as ReturnType<typeof setTimeout>);
  },
};

/** The live cache tracker methods used here; `CacheStateTracker` fits. */
export interface JobCache {
  state(model: CacheModelLike | undefined, query?: { keepAliveEnabled?: boolean }): CacheState;
  baselineLocal(model: CacheModelLike): Promise<CacheState>;
  probeLocal(model: CacheModelLike): Promise<CacheState>;
  observeRequest(request: CacheRequestLike): void;
  observeResponse(): void;
  observeMessageEnd(message: unknown): boolean;
  observeWarmPing(): void;
  observeGoalCacheWarmEntry(entry: unknown): boolean;
  reset(): void;
  setKeepAliveEnabled(enabled: boolean): void;
}

export type PrepareFn = (input: PrepareSourceInput) => PreparedSource | null;
export type GenerateFn = (input: Parameters<typeof generateCompaction>[0]) => Promise<GenerateOutcome>;

/** The resolved settings always carry both token budgets. */
export interface JobCompactionSettings extends CompactionSettings {
  reserveTokens: number;
  keepRecentTokens: number;
}

/** The live `ExtensionContext` surface the job handlers read. */
export interface JobContext extends GenerateContext {
  readonly agentDir: string;
  readonly hasUI: boolean;
  readonly mode: string;
  readonly ui: {
    notify(message: string, type?: "info" | "warning" | "error"): void;
    setStatus(key: string, text: string | undefined): void;
  };
  readonly sessionManager: {
    getBranch(): readonly SessionEntry[] | Promise<readonly SessionEntry[]>;
    getSessionId(): string;
  };
  isIdle(): boolean;
  hasPendingMessages(): boolean;
  isCompacting?(): boolean;
  getMessageRevision(): number;
  getContextUsage(): { tokens: number | null; contextWindow: number } | undefined;
  getCompactionSettings(): JobCompactionSettings;
  getSystemPrompt?(): string;
  onUserActivity?(listener: (kind: "draft" | "prompt") => void): () => void;
  getPromptCacheKeepAliveSettings?(): { enabled: boolean };
  applyCompaction(
    result: CompactionResult<EarlyCompactionDetails>,
    options: {
      reason: "extension";
      expectedRevision: number;
      expectedWarmAnchor: WarmAnchorSnapshot;
    },
  ): Promise<{ applied: boolean; reason: "ok" | "stale" | "rejected" }>;
}

/** The parts of a `session_compact` event this module reads. */
export interface CompactionEntryLike {
  id: string;
  summary: string;
  tokensBefore: number;
  details?: unknown;
}

export interface SessionCompactLike {
  accepted: boolean;
  reason: string;
  requestId: string;
  compactionEntry?: CompactionEntryLike;
}

export interface AgentEndLike {
  messages?: readonly unknown[];
  aborted?: boolean;
  willRetry?: boolean;
}

export interface InputLike {
  text: string;
  source: string;
  streamingBehavior?: "steer" | "followUp";
}

export interface MessageEndLike {
  message: unknown;
}

export interface BeforeProviderRequestLike {
  payload?: unknown;
  model?: CacheModelLike;
}

export interface JobSnapshot {
  phase: JobPhase;
  jobId: string | undefined;
  jobKind: JobKind | undefined;
  consecutiveFailures: number;
  cooldownUntil: number | null;
  lastPreparedTokens: number | null;
  lastAppliedTokens: number | null;
  lastYield: LastYield | undefined;
  thresholdCrossed: boolean;
}

export interface JobControllerOptions {
  readonly busy?: () => boolean;
  gate: GateResult;
  config: JobConfig;
  metrics: JobMetricsWriter | null;
  surface: VisibleSurface;
  cache: JobCache;
  initialOverrideState?: OverrideState | undefined;
  now?: (() => number) | undefined;
  random?: (() => number) | undefined;
  timers?: JobTimers | undefined;
  prepare?: PrepareFn | undefined;
  generate?: GenerateFn | undefined;
  idleIntervalMs?: number | undefined;
}

interface JobRecord {
  id: string;
  kind: JobKind;
  startedAt: number;
  source: PreparedSource;
  baselineTokens: number;
  anchor: WarmAnchorSnapshot;
  fingerprint: string;
  branchTailId: string;
  controller: AbortController;
  concise?: boolean;
  result?: CompactionResult<EarlyCompactionDetails>;
}

interface PendingStart {
  handle: JobTimerHandle;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Job kinds that rewrite an existing summary instead of appending notes. */
function rewritesPreviousSummary(kind: JobKind): boolean {
  return kind === "rewrite-consolidate" || kind === "rewrite";
}

function asRecord(value: unknown): Record<string, unknown> | undefined {
  return isRecord(value) ? value : undefined;
}

function finiteNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function finiteNonNegative(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : undefined;
}

/** The same measure `applyDecision` expects for a not-yet-appended prompt. */
export function estimatePromptTokens(text: string): number {
  return estimateTokens({ role: "user", content: [{ type: "text", text }], timestamp: 0 });
}

function lastAssistantStopReason(messages: readonly unknown[] | undefined): string | null {
  if (!messages) return null;
  for (let index = messages.length - 1; index >= 0; index--) {
    const message = asRecord(messages[index]);
    if (message?.role !== "assistant") continue;
    return typeof message.stopReason === "string" ? message.stopReason : null;
  }
  return null;
}

function structuralYield(entry: CompactionEntryLike | undefined):
  | { savedTokens: number; savingsRatio: number }
  | undefined {
  const details = asRecord(entry?.details);
  const yieldValue = asRecord(details?.structuralYield);
  const savedTokens = finiteNumber(yieldValue?.savedTokens);
  const savingsRatio = finiteNumber(yieldValue?.savingsRatio);
  if (savedTokens === undefined || savingsRatio === undefined) return undefined;
  return { savedTokens, savingsRatio };
}

function earlyJobId(entry: CompactionEntryLike | undefined): string | undefined {
  const details = asRecord(entry?.details);
  const early = asRecord(details?.earlyCompaction);
  return typeof early?.jobId === "string" ? early.jobId : undefined;
}

function estimatedAfterCompaction(entry: CompactionEntryLike): number {
  const yieldValue = structuralYield(entry);
  if (yieldValue !== undefined) {
    return Math.max(0, entry.tokensBefore - yieldValue.savedTokens);
  }
  // No structural yield (manual/core routes): the summary is the only part we
  // can name without re-projecting the branch. Conservative for growth checks.
  return Math.max(0, summaryTokens(entry.summary));
}

function readAssistantUsage(message: unknown):
  | { input: number; cacheRead: number; cacheWrite: number }
  | undefined {
  const record = asRecord(message);
  if (record?.role !== "assistant") return undefined;
  const usage = asRecord(record.usage);
  if (!usage) return undefined;
  const input = finiteNonNegative(usage.input);
  const cacheRead = finiteNonNegative(usage.cacheRead);
  const cacheWrite = finiteNonNegative(usage.cacheWrite);
  if (input === undefined || cacheRead === undefined || cacheWrite === undefined) {
    return undefined;
  }
  return { input, cacheRead, cacheWrite };
}

function hasPositiveAssistantUsage(message: unknown): boolean {
  const record = asRecord(message);
  if (record?.role !== "assistant") return false;
  if (record.stopReason === "aborted" || record.stopReason === "error") return false;
  const usage = asRecord(record.usage);
  if (!usage) return false;
  try {
    if (calculateContextTokens(usage as unknown as Parameters<typeof calculateContextTokens>[0]) > 0) {
      return true;
    }
  } catch {
    // Fall back to direct numeric field check below.
  }
  const total = finiteNonNegative(usage.totalTokens) ?? 0;
  const input = finiteNonNegative(usage.input) ?? 0;
  const output = finiteNonNegative(usage.output) ?? 0;
  const cacheRead = finiteNonNegative(usage.cacheRead) ?? 0;
  const cacheWrite = finiteNonNegative(usage.cacheWrite) ?? 0;
  return total > 0 || input + output + cacheRead + cacheWrite > 0;
}

function isCurrentTodoEntry(entry: SessionEntry): boolean {
  if (entry.type !== "custom") return false;
  return (
    entry.customType.startsWith("todowrite") ||
    entry.customType === "senpi.todo-state" ||
    entry.customType === "todo-list"
  );
}

function todosInCustomEntry(entry: SessionEntry): unknown[] {
  if (entry.type !== "custom") return [];
  const data = asRecord((entry as { data?: unknown }).data);
  if (!data) return [];
  if (Array.isArray(data.todos)) return data.todos;
  if (Array.isArray(data.phases)) {
    const tasks: unknown[] = [];
    for (const phase of data.phases) {
      const phaseRecord = asRecord(phase);
      if (Array.isArray(phaseRecord?.tasks)) tasks.push(...phaseRecord.tasks);
    }
    return tasks;
  }
  return [];
}

/**
 * The builtin restores a todo snapshot with a turn when the current todo list
 * is empty; a timer apply must not steal that turn (todo-bridge.js:129-149).
 */
function todoRestorePending(branch: readonly SessionEntry[]): boolean {
  let snapshotExists = false;
  let currentTodos: unknown[] | undefined;

  for (let index = branch.length - 1; index >= 0; index--) {
    const entry = branch[index];
    if (entry.type !== "custom") continue;
    if (entry.customType === "compaction.todo-snapshot") {
      const data = asRecord((entry as { data?: unknown }).data);
      if (
        data?.schema === "senpi.compaction.todo-snapshot.v1" &&
        Array.isArray(data.todos) &&
        data.todos.length > 0
      ) {
        snapshotExists = true;
      }
      continue;
    }
    if (currentTodos === undefined && isCurrentTodoEntry(entry)) {
      currentTodos = todosInCustomEntry(entry);
    }
  }

  return snapshotExists && (currentTodos ?? []).length === 0;
}

function discardToJobEndReason(
  reason: DiscardReason,
): "builtin-compact" | "fingerprint-mismatch" | "stale" | "aborted" | "failed" {
  switch (reason) {
    case "builtin-compact":
    case "session-before-compact":
      return "builtin-compact";
    case "context-edit":
    case "fingerprint-mismatch":
      return "fingerprint-mismatch";
    case "session-tree":
    case "model-select":
    case "stale":
    case "job-superseded":
      return "stale";
    case "session-shutdown":
    case "user-activity":
      return "aborted";
    default:
      return "failed";
  }
}

export class JobController {
  readonly #busy: () => boolean;
  readonly #gate: GateResult;
  readonly #active: boolean;
  readonly #config: JobConfig;
  readonly #metrics: JobMetricsWriter | null;
  readonly #surface: VisibleSurface;
  readonly #cache: JobCache;
  readonly #initialOverrideState: OverrideState | undefined;
  readonly #now: () => number;
  readonly #random: () => number;
  readonly #timers: JobTimers;
  readonly #prepare: PrepareFn;
  readonly #generate: GenerateFn;
  readonly #idleIntervalMs: number;

  #ctx: JobContext | undefined;
  #started = false;
  #retired = false;
  #token = 0;
  #phase: JobPhase = "EMPTY";
  #job: JobRecord | undefined;
  #pendingStart: PendingStart | undefined;
  #startRead: Promise<readonly SessionEntry[]> | undefined;
  #applyRead: {
    job: JobRecord;
    result: Promise<readonly SessionEntry[]>;
    revision: number;
  } | undefined;
  #idleTimer: JobTimerHandle | undefined;
  #unsubscribeActivity: (() => void) | undefined;
  #lastYieldValue: LastYield | undefined;
  #thresholdCrossed = false;
  #nextUsagePending = false;
  #lastPromptAt: number | null = null;
  #lastDraftAt: number | null = null;
  #lastAgentSettledAt: number | null = null;
  #runEnd: RunEndState | null = null;
  #lastAssistantStopReason: string | null = null;
  #lastPreparedTokens: number | null = null;
  #lastAppliedTokens: number | null = null;
  #startTimes: number[] = [];
  #consecutiveFailures = 0;
  #lastFailureAt: number | null = null;
  #cooldownUntil: number | null = null;
  #applyingJobId: string | undefined;
  #keepAliveEnabled = false;
  #lastCacheWarmEntryId: string | null = null;
  #cacheRead: { observeAgain: boolean } | undefined;
  #cacheCursorNeedsSeed = true;
  #jobSeq = 0;
  #sawUnreportedUsageTurn = false;
  #messagesSinceRealUsageTokens = 0;
  #lastProviderPayloadTokens: number | null = null;
  #cachedBranchEstimate: { revision: number; length: number; tailId: string; tokens: number } | undefined;
  #branchEstimateRead: { revision: number } | undefined;
  /**
   * Estimated tokens of the previous summary whose rewrite ran out of output
   * budget. While the previous summary is at least this large, a rewrite would
   * be cut again, so the next job appends notes instead. A smaller summary
   * (for example after a builtin compaction) allows rewrites again.
   */
  #rewriteHoldoffTokens: number | null = null;

  constructor(options: JobControllerOptions) {
    this.#busy = options.busy ?? (() => false);
    this.#gate = options.gate;
    this.#active = options.gate.state === "active";
    this.#config = options.config;
    this.#metrics = options.metrics;
    this.#surface = options.surface;
    this.#cache = options.cache;
    this.#initialOverrideState = options.initialOverrideState;
    this.#now = options.now ?? Date.now;
    this.#random = options.random ?? Math.random;
    this.#timers = options.timers ?? SYSTEM_TIMERS;
    this.#prepare = options.prepare ?? prepareSource;
    this.#generate = options.generate ?? generateCompaction;
    this.#idleIntervalMs = options.idleIntervalMs ?? 30_000;
  }

  snapshot(): JobSnapshot {
    return {
      phase: this.#phase,
      jobId: this.#job?.id,
      jobKind: this.#job?.kind,
      consecutiveFailures: this.#consecutiveFailures,
      cooldownUntil: this.#cooldownUntil,
      lastPreparedTokens: this.#lastPreparedTokens,
      lastAppliedTokens: this.#lastAppliedTokens,
      lastYield: this.#lastYieldValue === undefined ? undefined : { ...this.#lastYieldValue },
      thresholdCrossed: this.#thresholdCrossed,
    };
  }

  sessionStart(ctx: JobContext): void {
    this.#ctx = ctx;
    if (this.#retired || this.#started) return;
    this.#started = true;

    this.#emit("gate", {
      state: this.#gate.state,
      reason: this.#gate.state === "active" ? "ok" : this.#gate.reason,
    });
    if (this.#initialOverrideState !== undefined) {
      this.#emit("override", { state: this.#initialOverrideState });
    }

    if (!this.#active) return;

    this.#readKeepAlive(ctx);
    this.#cache.setKeepAliveEnabled(this.#keepAliveEnabled);
    this.#seedCacheWarmCursor();
    this.#observeUsage();

    try {
      const unsubscribe = ctx.onUserActivity?.((kind) => this.#onUserActivity(kind));
      if (typeof unsubscribe === "function") this.#unsubscribeActivity = unsubscribe;
    } catch {
      this.#recordInternalError("user-activity-subscribe");
    }

    try {
      this.#idleTimer = this.#timers.setInterval(() => this.#onIdleTimer(), this.#idleIntervalMs);
    } catch {
      this.#recordInternalError("idle-timer");
    }
  }

  sessionShutdown(): void {
    if (this.#retired) return;
    this.#retired = true;
    this.#invalidateReads();

    this.#cancelPendingStart();
    if (this.#idleTimer !== undefined) {
      try {
        this.#timers.clearInterval(this.#idleTimer);
      } catch {
        // Timers are best-effort during teardown.
      }
      this.#idleTimer = undefined;
    }
    try {
      this.#unsubscribeActivity?.();
    } catch {
      // A host that already dropped the subscription must not fail shutdown.
    }
    this.#unsubscribeActivity = undefined;

    if (this.#job) {
      this.#discard("session-shutdown", { accountFailure: false });
    }

    try {
      this.#surface.stop();
    } catch {
      // UI teardown is best-effort.
    }
    try {
      this.#metrics?.close();
    } catch {
      // A closed writer is already the desired end state.
    }
  }

  turnEnd(ctx: JobContext): void {
    if (!this.#bind(ctx)) return;
    try {
      this.#observeUsage();
      this.#observeNewCacheWarmEntries();
      this.#maybeStartJob();
    } catch {
      this.#recordInternalError("turn-end");
    }
  }

  agentEnd(ctx: JobContext, event: AgentEndLike): void {
    if (!this.#bind(ctx)) return;
    this.#runEnd = {
      aborted: event.aborted === true,
      willRetry: event.willRetry === true,
    };
    this.#lastAssistantStopReason = lastAssistantStopReason(event.messages);
    try {
      this.#observeNewCacheWarmEntries();
    } catch {
      this.#recordInternalError("agent-end");
    }
  }

  agentSettled(ctx: JobContext): void {
    if (!this.#bind(ctx)) return;
    this.#lastAgentSettledAt = this.#now();
    try {
      this.#observeUsage();
      this.#observeNewCacheWarmEntries();
      this.#maybeStartJob();

      const model = this.#ctx?.model;
      if (isLocalBaseUrl(model?.baseUrl) && model) {
        const token = this.#token;
        void this.#cache
          .baselineLocal(model)
          .then(() => {
            if (!this.#isLive(token) || !this.#branchContext(ctx)) return;
            this.#launchApply("agent_settled");
          })
          .catch(() => {
            if (this.#isLive(token) && this.#branchContext(ctx)) this.#recordInternalError("local-baseline");
          });
      } else {
        this.#launchApply("agent_settled");
      }
    } catch {
      this.#recordInternalError("agent-settled");
    }
  }

  async handleInput(ctx: JobContext, event: InputLike): Promise<void> {
    if (!this.#bind(ctx)) return;
    if (event.streamingBehavior !== undefined) return;
    if (event.source !== "interactive") return;

    try {
      this.#observeUsage();
      this.#observeNewCacheWarmEntries();
      if (this.#phase !== "READY") return;

      const model = this.#ctx?.model;
      if (isLocalBaseUrl(model?.baseUrl) && model) {
        // Never delay the prompt on a /slots round trip; refresh for the next
        // decision and use the cached result now.
        void this.#cache.probeLocal(model).catch(() => undefined);
      }

      await this.#attemptApply("input", estimatePromptTokens(event.text));
    } catch {
      this.#recordInternalError("input");
    }
  }

  sessionBeforeCompact(ctx: JobContext): void {
    if (!this.#bind(ctx)) return;
    this.#discard("session-before-compact");
  }

  sessionCompact(ctx: JobContext, event: SessionCompactLike): void {
    if (!this.#bind(ctx)) return;
    try {
      const accepted = event.accepted === true;
      const entry = accepted ? event.compactionEntry : undefined;
      const ownJobId = earlyJobId(entry);
      // A rejected apply has no compactionEntry, so its jobId is unavailable.
      // While this controller is APPLYING, a rejected session_compact is this
      // apply's own terminal event; the apply promise still owns its metric.
      const own =
        ownJobId !== undefined
          ? ownJobId === this.#job?.id || ownJobId === this.#applyingJobId
          : !accepted && this.#phase === "APPLYING" && this.#applyingJobId !== undefined;

      if (!own) {
        this.#emit("builtin_compact", {
          reason: event.reason,
          tokensBefore: entry?.tokensBefore ?? 0,
          requestId: event.requestId,
          compactionEntryId: entry?.id ?? "",
        });
        this.#discard("builtin-compact");
      }

      if (accepted && entry !== undefined) {
        this.#applyAcceptedCompaction(entry);
      }
    } catch {
      this.#recordInternalError("session-compact");
    }
  }

  sessionTree(ctx: JobContext): void {
    if (!this.#bind(ctx)) return;
    this.#discard("session-tree");
    this.#cache.reset();
    this.#runEnd = null;
    this.#lastAssistantStopReason = null;
    this.#lastPreparedTokens = null;
    this.#lastAppliedTokens = null;
    this.#thresholdCrossed = false;
    this.#resetFallbackState();
    this.#seedCacheWarmCursor();
  }

  modelSelect(ctx: JobContext): void {
    if (!this.#bind(ctx)) return;
    try {
      this.#readKeepAlive(ctx);
      this.#cache.setKeepAliveEnabled(this.#keepAliveEnabled);
      this.#cache.reset();
    } catch {
      this.#recordInternalError("model-select-cache");
    }
    this.#thresholdCrossed = false;
    this.#discard("model-select");
  }

  messageEnd(ctx: JobContext, event: MessageEndLike): void {
    if (!this.#bind(ctx)) return;
    try {
      this.#cache.observeMessageEnd(event.message);
      const record = asRecord(event.message);
      const role = typeof record?.role === "string" ? record.role : undefined;
      if (role === "assistant") {
        if (hasPositiveAssistantUsage(event.message)) {
          this.#sawUnreportedUsageTurn = false;
          this.#messagesSinceRealUsageTokens = 0;
          this.#lastProviderPayloadTokens = null;
        } else if (record?.stopReason !== "aborted" && record?.stopReason !== "error") {
          this.#sawUnreportedUsageTurn = true;
          this.#messagesSinceRealUsageTokens += estimateConservativeMessageTokens(event.message);
        }
      } else if (role !== undefined && role !== "system") {
        this.#messagesSinceRealUsageTokens += estimateConservativeMessageTokens(event.message);
      }
      if (!this.#nextUsagePending) return;
      const usage = readAssistantUsage(event.message);
      if (usage === undefined) return;
      this.#nextUsagePending = false;
      this.#emit("next_usage", {
        input: usage.input,
        cacheRead: usage.cacheRead,
        cacheWrite: usage.cacheWrite,
        systemHash: this.#systemHash(),
      });
    } catch {
      this.#recordInternalError("message-end");
    }
  }

  afterProviderResponse(ctx: JobContext): void {
    if (!this.#bind(ctx)) return;
    try {
      this.#cache.observeResponse();
    } catch {
      this.#recordInternalError("after-provider-response");
    }
  }

  beforeProviderRequest(ctx: JobContext, event: BeforeProviderRequestLike): void {
    if (!this.#bind(ctx)) return;
    try {
      this.#cache.observeRequest({
        payload: event.payload,
        model: event.model ?? ctx.model,
      });
      const payloadTokens = estimateConservativePayloadTokens(event.payload);
      if (payloadTokens > 0) {
        this.#lastProviderPayloadTokens = payloadTokens;
      }
    } catch {
      this.#recordInternalError("before-provider-request");
    }
  }

  observeWarmPing(): void {
    if (this.#retired || !this.#active) return;
    try {
      this.#cache.observeWarmPing();
    } catch {
      this.#recordInternalError("warm-ping");
    }
  }

  // -------------------------------------------------------------------------
  // Job start
  // -------------------------------------------------------------------------

  #bind(ctx: JobContext): boolean {
    if (this.#retired || !this.#active) return false;
    this.#ctx = ctx;
    return true;
  }

  #readKeepAlive(ctx: JobContext): void {
    try {
      this.#keepAliveEnabled = ctx.getPromptCacheKeepAliveSettings?.().enabled === true;
    } catch {
      this.#keepAliveEnabled = false;
    }
  }

  #onUserActivity(kind: "draft" | "prompt"): void {
    if (this.#retired || !this.#active) return;
    const at = this.#now();
    if (kind === "prompt") {
      this.#lastPromptAt = at;
    } else {
      this.#lastDraftAt = at;
    }
  }

  #maybeStartJob(): void {
    if (!this.#active || this.#retired) return;
    if (this.#phase !== "EMPTY" || this.#pendingStart || this.#startRead) return;
    const ctx = this.#ctx;
    if (!ctx) return;

    try {
      if (ctx.isCompacting?.() === true) return;
    } catch {
      return;
    }

    const usage = this.#observeUsage();
    if (!usage || usage.tokens === null || usage.window <= 0) return;

    const now = this.#now();
    const decision = shouldStartJob({
      contextTokens: usage.tokens,
      contextWindow: usage.window,
      growthSincePreparedTokens: this.#growthSincePrepared(usage.tokens),
      now,
      sessionStartTimes: this.#startTimes,
      cooldownUntil: this.#cooldownUntil,
      consecutiveFailures: this.#consecutiveFailures,
      lastFailureAt: this.#lastFailureAt,
      random: this.#random,
      config: this.#config.policy,
    });
    if (!decision.start) return;

    const jitter = decision.jitterMs ?? 0;
    if (jitter <= 0) {
      this.#startJobNow();
      return;
    }

    const token = this.#token;
    const handle = this.#timers.setTimeout(() => {
      if (!this.#isLive(token) || this.#pendingStart?.handle !== handle) return;
      this.#pendingStart = undefined;
      this.#startJobNow();
    }, jitter);
    this.#pendingStart = { handle };
  }

  #startJobNow(): void {
    if (!this.#active || this.#retired) return;
    if (this.#phase !== "EMPTY" || this.#pendingStart || this.#startRead) return;
    const ctx = this.#ctx;
    if (!ctx) return;

    try {
      const usage = this.#startUsage(ctx);
      if (!usage) return;
      const branch = ctx.sessionManager.getBranch();
      if (!("then" in branch)) {
        this.#startFromBranch(ctx, usage, branch);
        return;
      }

      const token = this.#token;
      this.#startRead = branch;
      void branch.then((entries) => {
        if (!this.#isLive(token) || this.#startRead !== branch) return;
        this.#startRead = undefined;
        const current = this.#branchContext(ctx);
        if (!current || this.#phase !== "EMPTY") return;
        const currentUsage = this.#startUsage(current);
        if (currentUsage) this.#startFromBranch(current, currentUsage, entries);
      }, () => {
        if (!this.#isLive(token) || this.#startRead !== branch) return;
        this.#startRead = undefined;
        if (this.#branchContext(ctx)) this.#recordInternalError("job-start");
      }).catch(() => {
        if (this.#isLive(token) && this.#branchContext(ctx)) this.#recordInternalError("job-start");
      });
    } catch {
      this.#recordInternalError("job-start");
    }
  }

  #startUsage(ctx: JobContext): { tokens: number; window: number; fallbackUsed: boolean } | undefined {
    if (ctx.isCompacting?.() === true) return undefined;
    const usage = this.#observeUsage();
    if (!usage || usage.tokens === null || usage.window <= 0) return undefined;

    // Re-check admission after jitter or an asynchronous read without adding
    // a second delay. Usage, growth and spend can move while waiting.
    const decision = shouldStartJob({
      contextTokens: usage.tokens,
      contextWindow: usage.window,
      growthSincePreparedTokens: this.#growthSincePrepared(usage.tokens),
      now: this.#now(),
      sessionStartTimes: this.#startTimes,
      cooldownUntil: this.#cooldownUntil,
      consecutiveFailures: this.#consecutiveFailures,
      lastFailureAt: this.#lastFailureAt,
      random: () => 0,
      config: this.#config.policy,
    });
    return decision.start ? { tokens: usage.tokens, window: usage.window, fallbackUsed: usage.fallbackUsed } : undefined;
  }

  #startFromBranch(
    ctx: JobContext,
    usage: { tokens: number; window: number; fallbackUsed: boolean },
    branch: readonly SessionEntry[],
  ): void {
    const settings = ctx.getCompactionSettings();
    const thresholdRatio = computeEffectiveThreshold(usage.window, this.#lastYieldValue);
    const source = this.#prepare({
      onUnsafeCut: reason => this.#emit("discard", { jobId: "prepare", reason }),
      branchEntries: branch,
      contextWindow: usage.window,
      thresholdRatio,
      settings: {
        keepRecentTokens: settings.keepRecentTokens,
        reserveTokens: settings.reserveTokens,
      },
    });
    if (!source) return;

    const anchor = createWarmAnchorSnapshot(source.firstKeptEntryId, branch);
    if (!anchor) return;
    const cutIndex = branch.findIndex((entry) => entry.id === source.firstKeptEntryId);
    if (cutIndex < 0) return;

    const previousSummaryTokens = summaryTokens(source.previousSummary ?? "");
    const chosenKind = nextJobKind({
      hasCompactionEntry: source.previousSummary !== undefined,
      mode: this.#config.mode,
      summaryTokens: previousSummaryTokens,
      notesBlocks: countNotesBlocks(source.previousSummary),
      config: this.#config.policy,
    });
    const kind: JobKind =
      rewritesPreviousSummary(chosenKind) &&
      this.#rewriteHoldoffTokens !== null &&
      previousSummaryTokens >= this.#rewriteHoldoffTokens
        ? "notes"
        : chosenKind;

    const baselineTokens = usage.fallbackUsed
      ? Math.max(source.tokensBefore, usage.tokens)
      : source.tokensBefore;

    const job: JobRecord = {
      id: `ec-${this.#now().toString(36)}-${++this.#jobSeq}`,
      kind,
      startedAt: this.#now(),
      source,
      baselineTokens,
      anchor,
      fingerprint: fingerprint(source.previousSummary, branch.slice(0, cutIndex)),
      branchTailId: branch[branch.length - 1]?.id ?? "",
      controller: new AbortController(),
    };

    this.#job = job;
    this.#phase = "GENERATING";
    this.#lastPreparedTokens = baselineTokens;
    this.#startTimes.push(this.#now());
    this.#emit("job_start", {
      jobId: job.id,
      kind,
      U: usage.tokens,
      W: usage.window,
    });
    this.#safeSurface(() => this.#surface.setState({ phase: "generating" }));

    const token = this.#token;
    void this.#runGeneration(job, token).catch(() => {
      // A throw after the generator settled must not leave the controller
      // stuck in GENERATING with no one to clear it.
      if (!this.#isLive(token) || this.#job !== job) return;
      this.#discard("stale");
      this.#recordInternalError("generation");
    });
  }

  #growthSincePrepared(usedTokens: number): number {
    if (this.#lastPreparedTokens === null) return usedTokens;
    return Math.max(0, usedTokens - this.#lastPreparedTokens);
  }

  async #runGeneration(job: JobRecord, token: number): Promise<void> {
    const manifestEnabled =
      this.#config.mode === "notes+manifest" || this.#config.manifest === true;
    let outcome: GenerateOutcome;
    try {
      outcome = await this.#generate({
        ctx: this.#ctx as GenerateContext,
        kind: job.kind,
        source: job.source,
        jobId: job.id,
        ...(manifestEnabled ? { manifest: true } : {}),
        ...(manifestEnabled && this.#config.manifestMaxChars !== undefined
          ? { manifestMaxChars: this.#config.manifestMaxChars }
          : {}),
        ...(job.concise ? { concise: true } : {}),
        signal: job.controller.signal,
      });
    } catch {
      outcome = { status: "failed", reason: "error" };
    }

    if (!this.#isLive(token) || this.#job !== job || this.#phase !== "GENERATING") {
      return;
    }

    const ms = Math.max(0, this.#now() - job.startedAt);

    if (outcome.status === "ok") {
      const ctx = this.#ctx;
      if (!ctx) return;
      let branch: readonly SessionEntry[];
      try {
        const read = ctx.sessionManager.getBranch();
        branch = "then" in read ? await read : read;
      } catch {
        if (this.#isLive(token) && this.#job === job && this.#branchContext(ctx)) {
          this.#discard("stale");
          this.#recordInternalError("generation");
        }
        return;
      }
      if (!this.#isLive(token) || this.#job !== job || !this.#branchContext(ctx)) return;
      const mutation = this.#mutationReason(job, branch);
      if (mutation !== undefined) {
        this.#discard(mutation);
        return;
      }
      if (outcome.result.firstKeptEntryId !== job.anchor.firstKeptEntryId) {
        this.#discard("stale");
        return;
      }
      job.result = outcome.result;
      this.#phase = "READY";
      const after = outcome.result.estimatedTokensAfter ?? outcome.result.tokensBefore;
      const saved = Math.max(0, outcome.result.tokensBefore - after);
      this.#safeSurface(() => this.#surface.setState({ phase: "ready", savedTokens: saved }));
      this.#emit("job_end", {
        jobId: job.id,
        outcome: "ready",
        reason: "ok",
        ms,
        inputTokens: outcome.result.usage?.input ?? 0,
        outputTokens: outcome.result.usage?.output ?? 0,
      });
      this.#observeUsage();
      return;
    }

    if (outcome.status === "skipped") {
      this.#emit("job_end", {
        jobId: job.id,
        outcome: "skipped",
        reason: outcome.reason,
        ms,
        inputTokens: 0,
        outputTokens: 0,
      });
      this.#clearJob(job);
      if (outcome.reason === "model-unresolved") {
        this.#safeSurface(() => this.#surface.warnModelUnresolved());
      }
      return;
    }

    if (outcome.status === "aborted") {
      this.#emit("job_end", {
        jobId: job.id,
        outcome: "aborted",
        reason: "aborted",
        ms,
        inputTokens: 0,
        outputTokens: 0,
      });
      this.#clearJob(job, "aborted");
      this.#noteFailure();
      return;
    }

    const reason =
      outcome.reason === "auth"
        ? "auth"
        : outcome.reason === "truncated"
          ? "truncated"
          : "failed";
    // The metrics line keeps the provider-error class; the footer stays coarse.
    const metricsReason =
      outcome.reason === "rate-limited" ||
      outcome.reason === "unavailable" ||
      outcome.reason === "rejected"
        ? outcome.reason
        : reason;
    this.#emit("job_end", {
      jobId: job.id,
      outcome: "failed",
      reason: metricsReason,
      ms,
      inputTokens: 0,
      outputTokens: 0,
    });
    if (
      reason === "truncated" &&
      rewritesPreviousSummary(job.kind) &&
      job.source.previousSummary !== undefined
    ) {
      this.#rewriteHoldoffTokens = summaryTokens(job.source.previousSummary);
      // The truncated rewrite is not counted as a failure: the same slot
      // retries once as a notes append, which has a much smaller output.
      if (this.#startNotesFallback(job, token)) return;
    }
    this.#clearJob(job, reason);
    this.#noteFailure();
  }

  /**
   * Replace a truncated rewrite with one notes append over the same source.
   * Returns false when usage is unreadable; the caller then records the
   * failure as usual.
   */
  #startNotesFallback(failed: JobRecord, token: number): boolean {
    const usage = this.#observeUsage();
    if (!usage || usage.tokens === null || usage.window <= 0) return false;

    const job: JobRecord = {
      id: `ec-${this.#now().toString(36)}-${++this.#jobSeq}`,
      kind: "notes",
      startedAt: this.#now(),
      source: failed.source,
      baselineTokens: failed.baselineTokens,
      anchor: failed.anchor,
      fingerprint: failed.fingerprint,
      branchTailId: failed.branchTailId,
      controller: new AbortController(),
      concise: true,
    };
    this.#job = job;
    this.#startTimes.push(this.#now());
    this.#emit("job_start", {
      jobId: job.id,
      kind: job.kind,
      U: usage.tokens,
      W: usage.window,
    });
    this.#safeSurface(() => this.#surface.setState({ phase: "retrying" }));

    void this.#runGeneration(job, token).catch(() => {
      if (!this.#isLive(token) || this.#job !== job) return;
      this.#discard("stale");
      this.#recordInternalError("generation");
    });
    return true;
  }

  // -------------------------------------------------------------------------
  // Apply
  // -------------------------------------------------------------------------

  #launchApply(site: ApplySite): void {
    const pending = this.#attemptApply(site, 0);
    if (pending !== undefined) {
      void pending.catch(() => this.#recordInternalError(`apply-${site}`));
    }
  }

  #attemptApply(site: ApplySite, tokensOfPrompt = 0): Promise<void> | undefined {
    if (!this.#active || this.#retired) return undefined;
    if (this.#phase !== "READY") return undefined;
    const job = this.#job;
    const ctx = this.#ctx;
    if (!job?.result || !ctx) return undefined;

    try {
      const token = this.#token;
      const currentContext = () =>
        this.#isLive(token) && this.#job === job && this.#phase === "READY"
          ? this.#branchContext(ctx)
          : undefined;
      let pending = this.#applyRead;
      if (!pending || pending.job !== job) {
        const branch = ctx.sessionManager.getBranch();
        if (!("then" in branch)) {
          return this.#applyFromBranch(job, ctx, site, tokensOfPrompt, branch);
        }
        let revision: number;
        try {
          revision = ctx.getMessageRevision();
        } catch (error) {
          void branch.catch(() => undefined);
          throw error;
        }
        pending = { job, result: branch, revision };
        this.#applyRead = pending;
        const read = pending;
        const clear = () => {
          if (this.#applyRead === read) this.#applyRead = undefined;
        };
        void branch.then(clear, () => {
          clear();
          if (currentContext()) this.#recordInternalError(`apply-${site}`);
        });
      }

      // Sites can share the branch, but evaluate their own policy. The first
      // eligible site enters APPLYING before another continuation can apply.
      const { result, revision } = pending;
      return result.then((entries) => {
        const current = currentContext();
        if (!current) return;
        try {
          // Do not pair a snapshot read before a mutation with a newer revision.
          if (current.getMessageRevision() !== revision) return;
          return this.#applyFromBranch(job, current, site, tokensOfPrompt, entries);
        } catch {
          if (currentContext()) this.#recordInternalError(`apply-${site}`);
        }
      }, () => undefined);
    } catch {
      this.#recordInternalError(`apply-${site}`);
      return undefined;
    }
  }

  #applyFromBranch(
    job: JobRecord,
    ctx: JobContext,
    site: ApplySite,
    tokensOfPrompt: number,
    branch: readonly SessionEntry[],
  ): Promise<void> | undefined {
    if (!job.result) return undefined;
    const mutation = this.#mutationReason(job, branch);
    if (mutation !== undefined) {
      this.#discard(mutation);
      return undefined;
    }

    const usage = this.#observeUsage({ branch });
    if (!usage || usage.tokens === null || usage.window <= 0) return undefined;

    const appended = Math.max(0, usage.tokens - job.baselineTokens);
    const allowance = Math.max(
      job.source.keepRecentEff,
      this.#config.policy.staleWindowRatio * usage.window,
    );
    if (appended > allowance) {
      this.#discard("stale");
      return undefined;
    }

    let cacheState: CacheState = "unknown";
    try {
      cacheState = this.#cache.state(ctx.model, {
        keepAliveEnabled: this.#keepAliveEnabled,
      });
    } catch {
      cacheState = "unknown";
    }

    const route = applyDecision({
      contextTokens: usage.tokens,
      contextWindow: usage.window,
      promptTokens: site === "input" ? tokensOfPrompt : 0,
      lastYield: this.#lastYieldValue,
      jobReady: true,
      tokensAppendedAfterCut: appended,
      effectiveKeepRecentTokens: job.source.keepRecentEff,
      anchorValid: true,
      fingerprintValid: true,
      estimatedTokensAfter:
        job.result.estimatedTokensAfter ??
        Math.max(0, job.result.tokensBefore - summaryTokens(job.result.summary)),
      idle: ctx.isIdle(),
      hasPendingMessages: ctx.hasPendingMessages(),
      compacting: ctx.isCompacting?.() === true,
      site,
      now: this.#now(),
      permission: {
        lastPromptAt: this.#lastPromptAt,
        lastAgentSettledAt: this.#lastAgentSettledAt,
        lastDraftAt: this.#lastDraftAt,
      },
      todoRestorePending: site === "timer" ? todoRestorePending(branch) : false,
      cache: cacheState,
      runEnd: this.#runEnd,
      lastAssistantStopReason: this.#lastAssistantStopReason,
      growthSinceAppliedTokens:
        this.#lastAppliedTokens === null
          ? usage.tokens
          : Math.max(0, usage.tokens - this.#lastAppliedTokens),
      config: this.#config.policy,
    });

    if (route === "none") return undefined;
    // The plan admits boundary applies only at agent_settled; the idle timer
    // is cold or threshold only.
    if (site === "timer" && route === "boundary") return undefined;

    return this.#performApply(job, route, site);
  }

  async #performApply(
    job: JobRecord,
    route: Exclude<ApplyRoute, "none">,
    site: ApplySite,
  ): Promise<void> {
    const ctx = this.#ctx;
    if (!ctx || !job.result) return;

    try {
      if (ctx.isCompacting?.() === true) {
        this.#discard("compacting");
        return;
      }
      // The decision above checked these; re-check at the apply boundary so a
      // prompt or run that started in between never lands under a summary.
      if (this.#busy() || !ctx.isIdle() || ctx.hasPendingMessages()) return;
    } catch {
      this.#recordInternalError("apply-precondition");
      return;
    }

    let revision: number;
    try {
      // Synchronous read immediately before the call, as AS:6127 requires.
      revision = ctx.getMessageRevision();
    } catch {
      this.#recordInternalError("apply-revision");
      return;
    }

    this.#phase = "APPLYING";
    this.#applyingJobId = job.id;

    let pending: Promise<{ applied: boolean; reason: "ok" | "stale" | "rejected" }>;
    try {
      pending = ctx.applyCompaction(job.result, {
        reason: "extension",
        expectedWarmAnchor: job.anchor,
        expectedRevision: revision,
      });
    } catch {
      if (this.#applyingJobId === job.id) this.#applyingJobId = undefined;
      if (this.#retired || this.#job !== job || this.#phase !== "APPLYING") return;
      this.#emitApply(job, route, site, "rejected");
      this.#discard("apply-rejected");
      return;
    }

    let result: { applied: boolean; reason: "ok" | "stale" | "rejected" } | undefined;
    try {
      result = await pending;
    } catch {
      result = undefined;
    }

    if (this.#applyingJobId === job.id) this.#applyingJobId = undefined;
    if (this.#retired || this.#job !== job || this.#phase !== "APPLYING") return;

    if (result?.applied === true && result.reason === "ok") {
      this.#emitApply(job, route, site, "ok");
      const after = job.result.estimatedTokensAfter ?? job.result.tokensBefore;
      this.#safeSurface(() =>
        this.#surface.recordApply({
          route,
          tokensBefore: job.result?.tokensBefore ?? job.source.tokensBefore,
          estimatedTokensAfter: after,
        }),
      );
      this.#job = undefined;
      this.#phase = "EMPTY";
      this.#safeSurface(() => this.#surface.setState({ phase: "idle" }));
      this.#noteSuccess();
      this.#lastAppliedTokens = after;
      this.#lastPreparedTokens = after;
      this.#thresholdCrossed = false;
      this.#nextUsagePending = true;
      return;
    }

    if (result?.reason === "stale") {
      this.#emitApply(job, route, site, "stale");
      this.#discard("stale");
      return;
    }

    this.#emitApply(job, route, site, "rejected");
    this.#discard("apply-rejected");
  }

  #emitApply(
    job: JobRecord,
    route: Exclude<ApplyRoute, "none">,
    site: ApplySite,
    result: "ok" | "stale" | "rejected",
  ): void {
    const compaction = job.result;
    if (!compaction) return;
    this.#emit("apply", {
      jobId: job.id,
      route,
      site,
      result,
      tokensBefore: compaction.tokensBefore,
      estimatedTokensAfter:
        compaction.estimatedTokensAfter ??
        Math.max(0, compaction.tokensBefore - summaryTokens(compaction.summary)),
      summaryTokens: summaryTokens(compaction.summary),
      notesBlocks: countNotesBlocks(compaction.summary),
    });
  }

  // -------------------------------------------------------------------------
  // Discard / staleness
  // -------------------------------------------------------------------------

  #mutationReason(job: JobRecord, entries: readonly SessionEntry[]): DiscardReason | undefined {
    const tailIndex = entries.findIndex((entry) => entry.id === job.branchTailId);
    if (tailIndex < 0) return "stale";

    for (let index = tailIndex + 1; index < entries.length; index++) {
      const entry = entries[index];
      if (entry.type === "context_edit") return "context-edit";
      if (entry.type === "compaction") return "builtin-compact";
    }

    if (!anchorMatches(job.anchor, entries)) return "stale";

    const cutIndex = entries.findIndex((entry) => entry.id === job.source.firstKeptEntryId);
    if (cutIndex < 0) return "stale";
    const current = fingerprint(job.source.previousSummary, entries.slice(0, cutIndex));
    if (current !== job.fingerprint) return "fingerprint-mismatch";
    return validateWarmCut(entries, job.anchor.firstKeptEntryId);
  }

  #discard(reason: DiscardReason, options: { accountFailure?: boolean } = {}): void {
    const job = this.#job;
    this.#invalidateReads();
    this.#cancelPendingStart();
    if (!job) {
      this.#surfaceIdle();
      return;
    }

    try {
      job.controller.abort();
    } catch {
      // Already aborted.
    }

    if (this.#phase === "GENERATING") {
      this.#emit("job_end", {
        jobId: job.id,
        outcome: "aborted",
        reason: discardToJobEndReason(reason),
        ms: Math.max(0, this.#now() - job.startedAt),
        inputTokens: 0,
        outputTokens: 0,
      });
    }

    this.#emit("discard", { jobId: job.id, reason });
    this.#job = undefined;
    this.#phase = "EMPTY";
    this.#surfaceIdle();

    if (options.accountFailure !== false) this.#noteFailure();
  }

  #clearJob(job: JobRecord, failure?: SurfaceFailureReason): void {
    if (this.#job !== job) return;
    this.#job = undefined;
    this.#phase = "EMPTY";
    if (failure === undefined) {
      this.#surfaceIdle();
    } else {
      this.#surfaceFailed(failure);
    }
  }

  #cancelPendingStart(): void {
    const pending = this.#pendingStart;
    if (!pending) return;
    this.#pendingStart = undefined;
    try {
      this.#timers.clearTimeout(pending.handle);
    } catch {
      // Best effort.
    }
  }

  #noteFailure(): void {
    this.#consecutiveFailures += 1;
    this.#lastFailureAt = this.#now();
    this.#cooldownUntil =
      this.#lastFailureAt + nextCooldownMs(this.#consecutiveFailures, this.#config.policy.cooldownStepsMs);
    if (this.#consecutiveFailures >= this.#config.policy.breakerFailureThreshold) {
      this.#safeSurface(() => this.#surface.warnBreakerOpened());
    }
  }

  #noteSuccess(): void {
    this.#consecutiveFailures = 0;
    this.#lastFailureAt = null;
    this.#cooldownUntil = null;
  }

  // -------------------------------------------------------------------------
  // Usage, threshold and compaction bookkeeping
  // -------------------------------------------------------------------------

  #observeUsage(
    options?: { branch?: readonly SessionEntry[] },
  ): { tokens: number | null; window: number; fallbackUsed: boolean } | undefined {
    const ctx = this.#ctx;
    if (!ctx) return undefined;
    try {
      const usage = ctx.getContextUsage();
      const window = usage?.contextWindow ?? ctx.model?.contextWindow ?? 0;
      const reportedTokens = usage?.tokens ?? null;
      let tokens = reportedTokens;
      let fallbackUsed = false;

      if (window > 0 && (reportedTokens === null || reportedTokens <= 0 || this.#sawUnreportedUsageTurn)) {
        const fallbackTokens = this.#estimateFallbackTokens(ctx, reportedTokens, options?.branch);
        if (fallbackTokens > 0) {
          const floor = reportedTokens !== null && reportedTokens > 0 ? reportedTokens : 0;
          const candidate = Math.max(floor, fallbackTokens);
          if (reportedTokens === null || reportedTokens <= 0 || candidate > reportedTokens) {
            tokens = candidate;
            fallbackUsed = true;
          }
        }
      }

      if (tokens !== null && window > 0) {
        const threshold = Math.round(
          window * computeEffectiveThreshold(window, this.#lastYieldValue),
        );
        if (tokens >= threshold) {
          if (!this.#thresholdCrossed) {
            this.#thresholdCrossed = true;
            this.#emit("threshold_cross", { U: tokens, T: threshold });
          }
        } else {
          this.#thresholdCrossed = false;
        }
      }
      return { tokens, window, fallbackUsed };
    } catch {
      this.#recordInternalError("usage");
      return undefined;
    }
  }

  #resetFallbackState(): void {
    this.#sawUnreportedUsageTurn = false;
    this.#messagesSinceRealUsageTokens = 0;
    this.#lastProviderPayloadTokens = null;
    this.#cachedBranchEstimate = undefined;
    this.#branchEstimateRead = undefined;
  }

  #estimateFallbackTokens(
    ctx: JobContext,
    reportedTokens: number | null,
    providedBranch?: readonly SessionEntry[],
  ): number {
    let systemPrompt = "";
    try {
      systemPrompt = ctx.getSystemPrompt?.() ?? "";
    } catch {
      systemPrompt = "";
    }

    let branchTokens = 0;
    try {
      const revision = ctx.getMessageRevision();
      if (providedBranch !== undefined) {
        const tailId = providedBranch[providedBranch.length - 1]?.id ?? "";
        if (
          this.#cachedBranchEstimate?.revision === revision &&
          this.#cachedBranchEstimate.length === providedBranch.length &&
          this.#cachedBranchEstimate.tailId === tailId
        ) {
          branchTokens = this.#cachedBranchEstimate.tokens;
        } else {
          branchTokens = estimateConservativeBranchTokens(providedBranch, systemPrompt);
          this.#cachedBranchEstimate = { revision, length: providedBranch.length, tailId, tokens: branchTokens };
        }
      } else {
        const branch = ctx.sessionManager.getBranch();
        if (!("then" in branch)) {
          const tailId = branch[branch.length - 1]?.id ?? "";
          if (
            this.#cachedBranchEstimate?.revision === revision &&
            this.#cachedBranchEstimate.length === branch.length &&
            this.#cachedBranchEstimate.tailId === tailId
          ) {
            branchTokens = this.#cachedBranchEstimate.tokens;
          } else {
            branchTokens = estimateConservativeBranchTokens(branch, systemPrompt);
            this.#cachedBranchEstimate = { revision, length: branch.length, tailId, tokens: branchTokens };
          }
        } else {
          branchTokens = this.#cachedBranchEstimate?.tokens ?? 0;
          if (
            this.#cachedBranchEstimate?.revision !== revision &&
            this.#branchEstimateRead?.revision !== revision
          ) {
            this.#refreshBranchEstimateAsync(ctx, revision, branch, systemPrompt);
          }
        }
      }
    } catch {
      branchTokens = this.#cachedBranchEstimate?.tokens ?? 0;
    }

    const systemTokens =
      systemPrompt.length > 0 ? estimateConservativeMessageTokens({ role: "system", content: systemPrompt }) : 0;
    const messageAccumulator =
      this.#messagesSinceRealUsageTokens > 0
        ? (reportedTokens !== null && reportedTokens > 0 ? reportedTokens : systemTokens) +
          this.#messagesSinceRealUsageTokens
        : 0;

    return Math.max(
      branchTokens,
      this.#lastProviderPayloadTokens ?? 0,
      messageAccumulator,
    );
  }

  #refreshBranchEstimateAsync(
    ctx: JobContext,
    revision: number,
    branch: Promise<readonly SessionEntry[]>,
    systemPrompt: string,
  ): void {
    const token = this.#token;
    const marker = { revision };
    this.#branchEstimateRead = marker;
    void branch.then(
      (entries) => {
        if (this.#branchEstimateRead === marker) this.#branchEstimateRead = undefined;
        if (!this.#isLive(token) || !this.#branchContext(ctx)) return;
        const tokens = estimateConservativeBranchTokens(entries, systemPrompt);
        this.#cachedBranchEstimate = {
          revision,
          length: entries.length,
          tailId: entries[entries.length - 1]?.id ?? "",
          tokens,
        };
        this.#observeUsage({ branch: entries });
        this.#maybeStartJob();
      },
      () => {
        if (this.#branchEstimateRead === marker) this.#branchEstimateRead = undefined;
      },
    );
  }

  #applyAcceptedCompaction(entry: CompactionEntryLike): void {
    this.#thresholdCrossed = false;
    this.#nextUsagePending = true;
    this.#resetFallbackState();

    const yieldValue = structuralYield(entry);
    if (yieldValue !== undefined) {
      this.#lastYieldValue = {
        savedTokens: yieldValue.savedTokens,
        tokensBefore: entry.tokensBefore,
      };
    }

    const after = estimatedAfterCompaction(entry);
    this.#lastAppliedTokens = after;
    this.#lastPreparedTokens = after;
    this.#observeNewCacheWarmEntries();
  }

  #seedCacheWarmCursor(): void {
    this.#cacheCursorNeedsSeed = true;
    this.#lastCacheWarmEntryId = null;
    this.#observeNewCacheWarmEntries();
  }

  #observeNewCacheWarmEntries(): void {
    const ctx = this.#ctx;
    if (!ctx) return;
    if (this.#cacheRead) {
      this.#cacheRead.observeAgain = true;
      return;
    }

    try {
      const branch = ctx.sessionManager.getBranch();
      if (!("then" in branch)) {
        this.#observeCacheBranch(branch);
        return;
      }
      // Serialize cursor updates and coalesce any events during the read into
      // one rescan. A late snapshot cannot overwrite a newer cursor.
      const read = { observeAgain: false };
      this.#cacheRead = read;
      const finish = (entries?: readonly SessionEntry[]) => {
        if (this.#cacheRead !== read) return;
        this.#cacheRead = undefined;
        if (!this.#branchContext(ctx)) return;
        if (entries) this.#observeCacheBranch(entries);
        if (read.observeAgain) this.#observeNewCacheWarmEntries();
      };
      void branch.then(finish, () => finish()).catch(() => undefined);
    } catch {
      return;
    }
  }

  #observeCacheBranch(branch: readonly SessionEntry[]): void {
    const cursor = this.#lastCacheWarmEntryId === null
      ? -1
      : branch.findIndex((entry) => entry.id === this.#lastCacheWarmEntryId);
    if (this.#cacheCursorNeedsSeed || (this.#lastCacheWarmEntryId !== null && cursor < 0)) {
      // Seed from the same snapshot on startup or rewrite, without replaying
      // historical cache events or fetching another, possibly different branch.
      this.#cacheCursorNeedsSeed = false;
      this.#lastCacheWarmEntryId = null;
      for (let index = branch.length - 1; index >= 0; index--) {
        const entry = branch[index];
        if (entry.type === "custom" && entry.customType === GOAL_CACHE_WARMUP_ENTRY_TYPE) {
          this.#lastCacheWarmEntryId = entry.id;
          break;
        }
      }
      return;
    }

    for (let index = cursor + 1; index < branch.length; index++) {
      const entry = branch[index];
      if (entry.type !== "custom" || entry.customType !== GOAL_CACHE_WARMUP_ENTRY_TYPE) {
        continue;
      }
      try {
        this.#cache.observeGoalCacheWarmEntry(entry);
      } catch {
        // Cache evidence is optional.
      }
      this.#lastCacheWarmEntryId = entry.id;
    }
  }

  #systemHash(): string {
    let text = "";
    try {
      text = this.#ctx?.getSystemPrompt?.() ?? "";
    } catch {
      text = "";
    }
    return createHash("sha256").update(text, "utf8").digest("hex").slice(0, 12);
  }

  // -------------------------------------------------------------------------
  // Idle timer and small helpers
  // -------------------------------------------------------------------------

  #onIdleTimer(): void {
    const token = this.#token;
    if (!this.#isLive(token)) return;
    if (this.#phase === "APPLYING") return;
    void this.#runIdleTimer(token).catch(() => {
      if (this.#isLive(token)) this.#recordInternalError("timer");
    });
  }

  async #runIdleTimer(token: number): Promise<void> {
    if (!this.#isLive(token)) return;
    const ctx = this.#ctx;
    if (!ctx) return;
    try {
      if (!ctx.isIdle()) return;
      this.#observeUsage();
      this.#observeNewCacheWarmEntries();

      const model = ctx.model;
      if (isLocalBaseUrl(model?.baseUrl) && model) {
        await this.#cache.probeLocal(model);
        if (!this.#isLive(token) || !this.#branchContext(ctx)) return;
      }

      const pending = this.#attemptApply("timer", 0);
      if (pending !== undefined) await pending;
    } catch {
      if (this.#isLive(token)) this.#recordInternalError("timer");
    }
  }

  #branchContext(ctx: JobContext): JobContext | undefined {
    return this.#ctx?.sessionManager === ctx.sessionManager ? this.#ctx : undefined;
  }

  #invalidateReads(): void {
    this.#token += 1;
    this.#startRead = undefined;
    this.#applyRead = undefined;
    this.#cacheRead = undefined;
    this.#branchEstimateRead = undefined;
  }

  #isLive(token: number): boolean {
    return !this.#retired && token === this.#token;
  }

  #surfaceIdle(): void {
    if (!this.#active || this.#retired) return;
    this.#safeSurface(() => this.#surface.setState({ phase: "idle" }));
  }

  #surfaceFailed(reason: SurfaceFailureReason): void {
    if (!this.#active || this.#retired) return;
    this.#safeSurface(() => this.#surface.setState({ phase: "failed", reason }));
  }

  #safeSurface(action: () => void): void {
    try {
      action();
    } catch {
      // UI failures must not take down a session or a job.
    }
  }

  #emit<E extends MetricsEventName>(event: E, fields: MetricsFieldsFor<E>): void {
    if (!this.#metrics) return;
    try {
      this.#metrics.write(event, fields);
    } catch {
      // Metrics are diagnostics: a rejected line must never affect the job.
    }
  }

  #recordInternalError(label: string): void {
    if (this.#retired) return;
    this.#emit("job_end", {
      jobId: this.#job?.id ?? `internal-${label}`,
      outcome: "failed",
      reason: "failed",
      ms: 0,
      inputTokens: 0,
      outputTokens: 0,
    });
  }
}
