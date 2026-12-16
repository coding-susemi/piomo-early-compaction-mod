import { describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { appendFileSync, existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI, ExtensionContext, SessionEntry } from "@code-yeongyu/senpi";
import { GOAL_CACHE_WARMUP_ENTRY_TYPE, type CacheRequestLike } from "../src/cache-state";
import {
  createEarlyCompactionExtension,
  type EarlyCompactionHandle,
  type ExtensionConfig,
} from "../src/extension";
import type { GenerateInput, GenerateOutcome } from "../src/generate";
import type { GateResult } from "../src/gate";
import {
  estimatePromptTokens,
  type JobCache,
  type JobContext,
  type JobMetricsWriter,
  type JobTimerHandle,
  type JobTimers,
} from "../src/job";
import type { MetricsEventName, MetricsFieldsFor } from "../src/metrics";
import type { ActivateResult, InstallOverrideResult } from "../src/override";
import { DEFAULTS, type CacheState, type PolicyConfig } from "../src/policy";
import { prepareSource, type PrepareSourceInput, type PreparedSource } from "../src/prepare";
import { STATUS_KEY } from "../src/surface";

const TIMESTAMP = new Date(0).toISOString();
const SYSTEM_PROMPT = "system prompt";
const BASE_NOW = 1_000_000;

type ApplyOutcome = { applied: boolean; reason: "ok" | "stale" | "rejected" };

// ---------------------------------------------------------------------------
// Fakes
// ---------------------------------------------------------------------------

class FakeUI {
  readonly status: Array<{ key: string; text: string | undefined }> = [];
  readonly notices: Array<{ message: string; type: string | undefined }> = [];

  setStatus(key: string, text: string | undefined): void {
    this.status.push({ key, text });
  }

  notify(message: string, type?: "info" | "warning" | "error"): void {
    this.notices.push({ message, type });
  }
}

class FakeMetrics implements JobMetricsWriter {
  readonly events: Array<{
    event: MetricsEventName;
    fields: Record<string, unknown>;
  }> = [];
  closed = false;

  write<E extends MetricsEventName>(event: E, fields: MetricsFieldsFor<E>): void {
    if (this.closed) throw new Error("metrics closed");
    this.events.push({
      event,
      fields: fields as unknown as Record<string, unknown>,
    });
  }

  close(): void {
    this.closed = true;
  }

  find(event: MetricsEventName): Array<{ event: MetricsEventName; fields: Record<string, unknown> }> {
    return this.events.filter((entry) => entry.event === event);
  }
}

interface FakeInterval {
  cb: () => void;
  ms: number;
  handle: JobTimerHandle;
  cleared: boolean;
}

interface FakeTimeout {
  cb: () => void;
  ms: number;
  handle: JobTimerHandle;
  cleared: boolean;
}

class FakeTimers implements JobTimers {
  readonly intervals: FakeInterval[] = [];
  readonly timeouts: FakeTimeout[] = [];

  #handle(): JobTimerHandle {
    return { unref: () => undefined };
  }

  setInterval(callback: () => void, ms: number): JobTimerHandle {
    const handle = this.#handle();
    this.intervals.push({ cb: callback, ms, handle, cleared: false });
    return handle;
  }

  clearInterval(handle: JobTimerHandle): void {
    const interval = this.intervals.find((entry) => entry.handle === handle);
    if (interval) interval.cleared = true;
  }

  setTimeout(callback: () => void, ms: number): JobTimerHandle {
    const handle = this.#handle();
    this.timeouts.push({ cb: callback, ms, handle, cleared: false });
    return handle;
  }

  clearTimeout(handle: JobTimerHandle): void {
    const timeout = this.timeouts.find((entry) => entry.handle === handle);
    if (timeout) timeout.cleared = true;
  }

  runIntervals(): void {
    for (const interval of [...this.intervals]) {
      if (!interval.cleared) interval.cb();
    }
  }

  runTimeouts(): void {
    for (const timeout of [...this.timeouts]) {
      if (timeout.cleared) continue;
      timeout.cleared = true;
      timeout.cb();
    }
  }
}

class FakeCache implements JobCache {
  stateValue: CacheState = "unknown";
  readonly calls: string[] = [];
  lastRequest: CacheRequestLike | undefined;

  state(): CacheState {
    this.calls.push("state");
    return this.stateValue;
  }

  async baselineLocal(): Promise<CacheState> {
    this.calls.push("baseline");
    return this.stateValue;
  }

  async probeLocal(): Promise<CacheState> {
    this.calls.push("probe");
    return this.stateValue;
  }

  observeRequest(request: CacheRequestLike): void {
    this.calls.push("request");
    this.lastRequest = request;
  }

  observeResponse(): void {
    this.calls.push("response");
  }

  observeMessageEnd(): boolean {
    this.calls.push("message");
    return true;
  }

  observeWarmPing(): void {
    this.calls.push("ping");
  }

  observeGoalCacheWarmEntry(): boolean {
    this.calls.push("goal");
    return true;
  }

  reset(): void {
    this.calls.push("reset");
  }

  setKeepAliveEnabled(): void {
    this.calls.push("keepalive");
  }
}

const MODEL = {
  id: "claude-sonnet",
  name: "Claude Sonnet",
  api: "anthropic-messages",
  provider: "anthropic",
  baseUrl: "https://api.example.test/v1",
  cacheRetention: "short",
  contextWindow: 100_000,
  maxTokens: 8_192,
  input: ["text"],
  reasoning: false,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
};

class FakeContext {
  sessionFile?: string;
  usage: { tokens: number | null; contextWindow: number } = {
    tokens: 50_000,
    contextWindow: 100_000,
  };
  branch: SessionEntry[] = makeBranch();
  idle = true;
  pending = false;
  compacting = false;
  revision = 1;
  readonly settings = {
    enabled: true,
    reserveTokens: 16_384,
    keepRecentTokens: 20_000,
    speculativeEnabled: true,
    idleCompactionEnabled: true,
  };
  readonly model = MODEL;
  readonly modelRegistry = {
    find: () => undefined,
    getApiKeyAndHeaders: async () => ({ ok: false }),
    complete: async () => {
      throw new Error("the fake job test never calls the real generator");
    },
  };
  readonly sessionManager = {
    getBranch: () => {
      if (this.branchError) throw new Error("branch unavailable");
      return this.readBranch?.() ?? this.branch;
    },
    getSessionId: () => "session-1",
    getSessionFile: () => this.sessionFile,
  };
  branchError = false;
  readBranch?: () => Promise<SessionEntry[]>;
  readonly agentDir = "C:/tmp/early-compaction-job-test";
  readonly hasUI = true;
  readonly mode = "tui";
  readonly ui = new FakeUI();
  readonly activityListeners: Array<(kind: "draft" | "prompt") => void> = [];
  activityUnsubscribed = false;

  readonly applyCalls: Array<{
    result: unknown;
    options: Record<string, unknown>;
  }> = [];
  applyOutcome: "ok" | "stale" | "rejected" = "ok";
  applyDeferred = false;
  #pendingApply: ((value: ApplyOutcome) => void) | undefined;

  isIdle(): boolean {
    return this.idle;
  }

  hasPendingMessages(): boolean {
    return this.pending;
  }

  isCompacting(): boolean {
    return this.compacting;
  }

  getMessageRevision(): number {
    return this.revision;
  }

  getContextUsage(): { tokens: number | null; contextWindow: number } {
    return this.usage;
  }

  getCompactionSettings(): typeof this.settings {
    return this.settings;
  }

  getCompactionModel(): undefined {
    return undefined;
  }

  getSystemPrompt(): string {
    return SYSTEM_PROMPT;
  }

  getPromptCacheKeepAliveSettings(): { enabled: boolean } {
    return { enabled: false };
  }

  onUserActivity(listener: (kind: "draft" | "prompt") => void): () => void {
    this.activityListeners.push(listener);
    return () => {
      this.activityUnsubscribed = true;
      const index = this.activityListeners.indexOf(listener);
      if (index >= 0) this.activityListeners.splice(index, 1);
    };
  }

  emitActivity(kind: "draft" | "prompt"): void {
    for (const listener of [...this.activityListeners]) listener(kind);
  }

  applyCompaction(result: unknown, options: unknown): Promise<ApplyOutcome> {
    this.applyCalls.push({ result, options: options as Record<string, unknown> });
    if (this.applyDeferred) {
      return new Promise<ApplyOutcome>((resolve) => {
        this.#pendingApply = resolve;
      });
    }
    return Promise.resolve(
      this.applyOutcome === "ok"
        ? { applied: true, reason: "ok" }
        : { applied: false, reason: this.applyOutcome },
    );
  }

  resolveApply(result: ApplyOutcome = { applied: true, reason: "ok" }): void {
    const resolve = this.#pendingApply;
    this.#pendingApply = undefined;
    resolve?.(result);
  }
}

class FakeBus {
  readonly handlers = new Map<string, Array<(data: unknown) => void>>();

  on(channel: string, handler: (data: unknown) => void): () => void {
    const list = this.handlers.get(channel) ?? [];
    list.push(handler);
    this.handlers.set(channel, list);
    return () => {
      const current = this.handlers.get(channel) ?? [];
      const index = current.indexOf(handler);
      if (index >= 0) current.splice(index, 1);
    };
  }

  emit(channel: string, data: unknown): void {
    for (const handler of [...(this.handlers.get(channel) ?? [])]) handler(data);
  }
}

type Handler = (event: unknown, ctx: unknown) => unknown;

class FakePi {
  readonly sessionKind = "interactive" as const;
  readonly handlers = new Map<string, Handler[]>();
  readonly onCalls: string[] = [];
  readonly commands: Array<{ name: string; options: unknown }> = [];
  readonly events = new FakeBus();

  constructor(private readonly lifecycle: string[]) {}

  on(event: string, handler: Handler): () => void {
    this.onCalls.push(event);
    this.lifecycle.push(`on:${event}`);
    const list = this.handlers.get(event) ?? [];
    list.push(handler);
    this.handlers.set(event, list);
    return () => {
      const current = this.handlers.get(event) ?? [];
      const index = current.indexOf(handler);
      if (index >= 0) current.splice(index, 1);
    };
  }

  registerCommand(name: string, options: unknown): void {
    this.commands.push({ name, options });
  }

  callHandler(event: string, payload: unknown, ctx: unknown): unknown {
    return this.handlers.get(event)?.[0]?.(payload, ctx);
  }

  async emit(event: string, payload: unknown, ctx: unknown): Promise<unknown> {
    let result: unknown;
    for (const handler of [...(this.handlers.get(event) ?? [])]) {
      result = await handler(payload, ctx);
    }
    return result;
  }
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

function message(
  id: string,
  parentId: string | null,
  role: "user" | "assistant",
  text: string,
  stopReason?: string,
): SessionEntry {
  return {
    id,
    parentId,
    timestamp: TIMESTAMP,
    type: "message",
    message: {
      role,
      content: [{ type: "text", text }],
      timestamp: 0,
      ...(stopReason === undefined ? {} : { stopReason }),
    },
  } as unknown as SessionEntry;
}

function makeBranch(): SessionEntry[] {
  return [
    message("u1", null, "user", "u".repeat(8_000)),
    message("a1", "u1", "assistant", "first answer"),
    message("u2", "a1", "user", "recent request"),
    message("a2", "u2", "assistant", "done", "stop"),
  ];
}

function preparedSource(tokensBefore = 50_000): PreparedSource {
  return {
    spanMessages: [
      {
        role: "user",
        content: [{ type: "text", text: "u".repeat(8_000) }],
        timestamp: 0,
      },
      {
        role: "assistant",
        content: [{ type: "text", text: "first answer" }],
        timestamp: 0,
      },
    ] as unknown as PreparedSource["spanMessages"],
    firstKeptEntryId: "u2",
    tokensBefore,
    firstSpanEntryId: "u1",
    lastSpanEntryId: "a1",
    isSplitTurn: false,
    keepRecentEff: 1_024,
  };
}

function okOutcome(tokensBefore = 50_000, estimatedAfter = 20_000): GenerateOutcome {
  return {
    status: "ok",
    result: {
      summary: "SUMMARY",
      firstKeptEntryId: "u2",
      tokensBefore,
      estimatedTokensAfter: estimatedAfter,
      usage: {
        input: 100,
        output: 20,
        cacheRead: 0,
        cacheWrite: 0,
        totalTokens: 120,
        cost: {
          input: 0,
          output: 0,
          cacheRead: 0,
          cacheWrite: 0,
          total: 0,
        },
      },
      details: {
        schema: "senpi.compaction.summary.v1",
        origin: "piomo.early-compaction",
        earlyCompaction: {
          v: 1,
          kind: "notes",
          notesBlocks: 1,
          jobId: "generated",
        },
      },
    },
  };
}

function deferredGenerate(): {
  fn: (input: GenerateInput) => Promise<GenerateOutcome>;
  resolve: (outcome: GenerateOutcome) => void;
  reject: (error: unknown) => void;
} {
  let resolve: (outcome: GenerateOutcome) => void = () => undefined;
  let reject: (error: unknown) => void = () => undefined;
  return {
    fn: () =>
      new Promise<GenerateOutcome>((res, rej) => {
        resolve = res;
        reject = rej;
      }),
    resolve: (outcome) => resolve(outcome),
    reject: (error) => reject(error),
  };
}

function makeConfig(
  mode: ExtensionConfig["mode"] = "notes",
  policy: Partial<PolicyConfig> = {},
): ExtensionConfig {
  return {
    mode,
    policy: { ...DEFAULTS, startJitterMaxMs: 0, ...policy },
    allowRpcInteractive: false,
  };
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

interface HarnessOptions {
  rotationRoot?: string;
  gate?: GateResult;
  activation?: ActivateResult;
  install?: InstallOverrideResult;
  config?: ExtensionConfig;
  policy?: Partial<PolicyConfig>;
  generate?: (input: GenerateInput) => Promise<GenerateOutcome>;
  prepare?: (input: PrepareSourceInput) => PreparedSource | null;
  createCache?: (now: () => number) => JobCache;
  random?: () => number;
}

interface Harness {
  pi: FakePi;
  ctx: FakeContext;
  metrics: FakeMetrics;
  timers: FakeTimers;
  cache: FakeCache;
  handle: EarlyCompactionHandle;
  lifecycle: string[];
  activateCalls: unknown[];
  deactivateCalls: unknown[];
  generateCalls: GenerateInput[];
  prepareCalls: PrepareSourceInput[];
  advance(ms: number): void;
}

async function makeHarness(options: HarnessOptions = {}): Promise<Harness> {
  const lifecycle: string[] = [];
  const pi = new FakePi(lifecycle);
  const ctx = new FakeContext();
  const metrics = new FakeMetrics();
  const timers = new FakeTimers();
  const cache = new FakeCache();
  const activateCalls: unknown[] = [];
  const deactivateCalls: unknown[] = [];
  const generateCalls: GenerateInput[] = [];
  const prepareCalls: PrepareSourceInput[] = [];
  let nowMs = BASE_NOW;
  const now = () => nowMs;
  const config = options.config ?? makeConfig("notes", options.policy ?? {});
  const generate = options.generate ?? (async ({ source }: GenerateInput) => {
    const outcome = okOutcome();
    if (outcome.status !== "ok") throw new Error("expected successful fixture");
    return { ...outcome, result: { ...outcome.result, firstKeptEntryId: source.firstKeptEntryId } };
  });
  const prepare = options.prepare ?? (() => preparedSource());
  const install = options.install ?? { state: "installed" as const };
  const activation = options.activation ?? { state: "active" as const };

  const handle = createEarlyCompactionExtension(pi as unknown as ExtensionAPI, {
    rotationRoot: options.rotationRoot,
    installOverride: () => {
      lifecycle.push("install");
      return install;
    },
    gate: () => options.gate ?? { state: "active" },
    activateOverride: (sessionManager) => {
      activateCalls.push(sessionManager);
      return activation;
    },
    deactivateOverride: (sessionManager) => {
      deactivateCalls.push(sessionManager);
    },
    createMetrics: () => metrics,
    createCache: options.createCache ?? (() => cache),
    config,
    now,
    random: options.random ?? (() => 0),
    timers,
    prepare: (input) => {
      prepareCalls.push(input);
      return prepare(input);
    },
    generate: (input) => {
      generateCalls.push(input);
      return generate(input);
    },
  });

  await pi.emit("session_start", { type: "session_start", reason: "startup" }, ctx);

  return {
    pi,
    ctx,
    metrics,
    timers,
    cache,
    handle,
    lifecycle,
    activateCalls,
    deactivateCalls,
    generateCalls,
    prepareCalls,
    advance: (ms) => {
      nowMs += ms;
    },
  };
}

async function flush(): Promise<void> {
  for (let index = 0; index < 12; index++) await Promise.resolve();
}

async function startReady(h: Harness, usage?: number): Promise<void> {
  if (usage !== undefined) h.ctx.usage.tokens = usage;
  const returned = h.pi.callHandler("turn_end", { type: "turn_end" }, h.ctx);
  expect(returned).toBeUndefined();
  await flush();
  expect(h.handle.getSession()?.phase).toBe("READY");
}

async function settle(h: Harness): Promise<void> {
  await h.pi.emit("agent_settled", { type: "agent_settled" }, h.ctx);
  await flush();
}

function lastDiscard(h: Harness): Record<string, unknown> | undefined {
  return h.metrics.find("discard").at(-1)?.fields;
}

function lastApply(h: Harness): Record<string, unknown> | undefined {
  return h.metrics.find("apply").at(-1)?.fields;
}

function footerTexts(h: Harness): (string | undefined)[] {
  return h.ctx.ui.status.filter((call) => call.key === STATUS_KEY).map((call) => call.text);
}

function generatedKinds(h: Harness): string[] {
  return h.generateCalls.map((call) => call.kind);
}

function deferredBranch() {
  let resolve!: (entries: SessionEntry[]) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<SessionEntry[]>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

// ---------------------------------------------------------------------------
// Compile-time contract: the real ExtensionContext fits the handlers' type.
// ---------------------------------------------------------------------------

function acceptsJobContext(_ctx: JobContext): void {}
function acceptsRealExtensionContext(ctx: ExtensionContext): void {
  acceptsJobContext(ctx);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

describe("async session branches", () => {
  test("overlapping turn ends start and validate exactly one generation", async () => {
    const generation = deferredGenerate();
    const h = await makeHarness({ generate: generation.fn });
    const start = deferredBranch();
    h.ctx.readBranch = () => start.promise;

    for (let i = 0; i < 2; i++) {
      expect(h.pi.callHandler("turn_end", { type: "turn_end" }, h.ctx)).toBeUndefined();
    }
    expect(h.prepareCalls).toHaveLength(0);
    expect(h.generateCalls).toHaveLength(0);
    start.resolve(h.ctx.branch);
    await flush();
    expect(h.generateCalls).toHaveLength(1);

    const validation = deferredBranch();
    h.ctx.readBranch = () => validation.promise;
    generation.resolve(okOutcome());
    await flush();
    expect(h.handle.getSession()?.phase).toBe("GENERATING");
    validation.resolve(h.ctx.branch);
    await flush();
    expect(h.handle.getSession()?.phase).toBe("READY");
    expect(h.metrics.find("job_end").map(({ fields }) => fields.reason)).toEqual(["ok"]);
  });

  test("an invalidated start cannot clear or replace a new start, on resolve or reject", async () => {
    for (const reject of [false, true]) {
      const h = await makeHarness();
      const old = deferredBranch();
      const replacement = deferredBranch();
      h.ctx.readBranch = () => old.promise;
      h.pi.callHandler("turn_end", { type: "turn_end" }, h.ctx);
      h.ctx.readBranch = () => replacement.promise;
      h.pi.callHandler("session_tree", { type: "session_tree" }, h.ctx);
      h.pi.callHandler("turn_end", { type: "turn_end" }, h.ctx);

      if (reject) old.reject(new Error("old branch was closed"));
      else old.resolve(h.ctx.branch);
      await flush();
      expect(h.prepareCalls).toHaveLength(0);
      expect(h.metrics.find("job_end")).toHaveLength(0);
      replacement.resolve(h.ctx.branch);
      await flush();
      expect(h.handle.getSession()?.phase).toBe("READY");
      expect(h.generateCalls).toHaveLength(1);
    }
  });

  test("a rejected validation is stale, but a provider failure does not read validation", async () => {
    for (const status of ["ok", "failed"] as const) {
      const generation = deferredGenerate();
      const h = await makeHarness({ generate: generation.fn });
      h.ctx.readBranch = async () => h.ctx.branch;
      h.pi.callHandler("turn_end", { type: "turn_end" }, h.ctx);
      await flush();
      expect(h.handle.getSession()?.phase).toBe("GENERATING");

      let reads = 0;
      h.ctx.readBranch = async () => {
        reads++;
        throw new Error("branch unavailable");
      };
      generation.resolve(status === "ok" ? okOutcome() : { status, reason: "rate-limited" });
      await flush();
      expect(h.handle.getSession()?.phase).toBe("EMPTY");
      expect(h.handle.getSession()?.cooldownUntil).toBe(BASE_NOW + 60_000);
      expect(reads).toBe(status === "ok" ? 1 : 0);
      if (status === "ok") expect(lastDiscard(h)?.reason).toBe("stale");
      else expect(h.metrics.find("job_end").map(({ fields }) => fields.reason)).toEqual(["rate-limited"]);
    }
  });

  test("a late validation cannot publish or reclassify an invalidated generation", async () => {
    for (const reject of [false, true]) {
      const generation = deferredGenerate();
      const h = await makeHarness({ generate: generation.fn });
      h.pi.callHandler("turn_end", { type: "turn_end" }, h.ctx);
      const validation = deferredBranch();
      h.ctx.readBranch = () => validation.promise;
      generation.resolve(okOutcome());
      await flush();
      h.pi.callHandler("session_before_compact", { type: "session_before_compact" }, h.ctx);

      if (reject) validation.reject(new Error("validation branch closed"));
      else validation.resolve(h.ctx.branch);
      await flush();
      expect(h.handle.getSession()?.phase).toBe("EMPTY");
      expect(h.handle.getSession()?.consecutiveFailures).toBe(1);
      expect(h.metrics.find("job_end").map(({ fields }) => fields.outcome)).toEqual(["aborted"]);
    }
  });

  test("overlapping apply sites call the host once and an invalidated read never applies", async () => {
    for (const invalidate of [false, true]) {
      const h = await makeHarness();
      await startReady(h);
      h.cache.stateValue = "cold";
      h.ctx.revision = 42;
      h.ctx.applyDeferred = true;
      const branch = deferredBranch();
      h.ctx.readBranch = () => branch.promise;

      expect(h.pi.callHandler("agent_settled", { type: "agent_settled" }, h.ctx)).toBeUndefined();
      h.timers.runIntervals();
      expect(h.ctx.applyCalls).toHaveLength(0);
      if (invalidate) {
        h.pi.callHandler("model_select", { type: "model_select" }, h.ctx);
      }
      branch.resolve(h.ctx.branch);
      await flush();

      expect(h.ctx.applyCalls).toHaveLength(invalidate ? 0 : 1);
      if (!invalidate) {
        expect(h.ctx.applyCalls[0].options.expectedRevision).toBe(42);
        expect(h.handle.getSession()?.phase).toBe("APPLYING");
        h.ctx.resolveApply();
        await flush();
        expect(lastApply(h)?.result).toBe("ok");
      }
    }
  });

  test("a branch read crossing a revision change is not applied with the newer revision", async () => {
    const h = await makeHarness();
    await startReady(h);
    h.cache.stateValue = "cold";
    const branch = deferredBranch();
    h.ctx.readBranch = () => branch.promise;
    h.pi.callHandler("agent_settled", { type: "agent_settled" }, h.ctx);
    h.ctx.revision = 2;
    branch.resolve(h.ctx.branch);
    await flush();
    expect(h.ctx.applyCalls).toHaveLength(0);
    expect(h.handle.getSession()?.phase).toBe("READY");

    h.ctx.readBranch = async () => h.ctx.branch;
    await settle(h);
    expect(h.ctx.applyCalls).toHaveLength(1);
    expect(h.ctx.applyCalls[0].options.expectedRevision).toBe(2);
  });

  test("late cache observations cannot replay warm entries across a tree reset", async () => {
    const h = await makeHarness();
    const old = deferredBranch();
    const warmEntry = {
      type: "custom", customType: GOAL_CACHE_WARMUP_ENTRY_TYPE, id: "warm-1",
      parentId: "a2", timestamp: TIMESTAMP, data: {},
    } as SessionEntry;
    h.ctx.readBranch = () => old.promise;
    h.pi.callHandler("agent_end", { type: "agent_end" }, h.ctx);
    h.ctx.readBranch = async () => h.ctx.branch;
    h.pi.callHandler("session_tree", { type: "session_tree" }, h.ctx);
    await flush();
    old.resolve([...h.ctx.branch, warmEntry]);
    await flush();
    expect(h.cache.calls.filter((call) => call === "goal")).toHaveLength(0);

    h.ctx.branch = [...h.ctx.branch, warmEntry];
    h.pi.callHandler("agent_end", { type: "agent_end" }, h.ctx);
    await flush();
    h.pi.callHandler("agent_end", { type: "agent_end" }, h.ctx);
    await flush();
    expect(h.cache.calls.filter((call) => call === "goal")).toHaveLength(1);
  });
});

describe("load and session wiring", () => {
  test("t8s warns once at 20 MiB and marks pending at 25 MiB without rotating during a turn", async () => {
    const root = mkdtempSync(join(tmpdir(), "pressure-"));
    const h = await makeHarness({ rotationRoot: root });
    try {
      const levels: string[] = [];
      for (const level of ["PRESSURE_WARN", "ROTATION_PENDING"]) h.pi.events.on(level, () => levels.push(level));
      h.ctx.usage.tokens = 1;
      h.ctx.sessionFile = join(root, "t8s.jsonl");
      const MiB = 1024 * 1024;
      let written = 0;
      for (const size of [20 * MiB - 1, 20 * MiB, 25 * MiB - 1, 25 * MiB]) {
        const delta = size - written;
        appendFileSync(h.ctx.sessionFile, delta === 1 ? "\n" : `"${"x".repeat(delta - 2)}"`);
        written = size;
        await h.pi.emit("turn_end", {}, h.ctx);
        expect(levels).toEqual(size < 20 * MiB ? [] : size < 25 * MiB
          ? ["PRESSURE_WARN"] : ["PRESSURE_WARN", "ROTATION_PENDING"]);
      }
      expect(readdirSync(root)).toEqual(["t8s.jsonl"]);
    } finally {
      h.handle.dispose();
      rmSync(root, { recursive: true, force: true });
    }
  });

  test("t8s publishes one immutable handoff only after children, tools and compaction settle", async () => {
    const root = mkdtempSync(join(tmpdir(), "rotation-"));
    const h = await makeHarness({ rotationRoot: root });
    try {
      h.ctx.usage.tokens = 1;
      h.ctx.sessionFile = join(root, "t8s.jsonl");
      const transcript = "{}\n".repeat(10_000);
      writeFileSync(h.ctx.sessionFile, transcript);
      const dir = join(root, "state", "rotation-handoff");
      const file = join(dir, "session-1.json");
      const children = (activeCount: number) =>
        h.pi.events.emit("wake_source_state", { kind: "children", source: "senpi-task", activeCount });
      await h.pi.emit("turn_end", {}, h.ctx);
      expect(existsSync(file)).toBe(false);
      children(1);
      await settle(h);
      expect(existsSync(file)).toBe(false);
      children(0);
      await h.pi.emit("tool_execution_start", { toolCallId: "busy" }, h.ctx);
      await settle(h);
      expect(existsSync(file)).toBe(false);
      await h.pi.emit("tool_execution_end", { toolCallId: "busy" }, h.ctx);
      h.ctx.compacting = true;
      await settle(h);
      expect(existsSync(file)).toBe(false);
      h.ctx.compacting = false;
      await settle(h);
      h.advance(100);
      await settle(h);
      expect(readdirSync(dir)).toEqual(["session-1.json"]);
      expect(JSON.parse(readFileSync(file, "utf8"))).toEqual({
        v: 1, sessionId: "session-1", generation: 1, bytes: 30_000,
        lines: 10_000, children: 0, atMs: BASE_NOW, reason: "lines",
      });
      expect(readFileSync(h.ctx.sessionFile, "utf8")).toBe(transcript);
    } finally {
      h.handle.dispose();
      rmSync(root, { recursive: true, force: true });
    }
  });
  test("installOverride runs before handlers; an active session opens the surface, metrics, timer and activity", async () => {
    const h = await makeHarness();

    expect(h.lifecycle[0]).toBe("install");
    expect(h.lifecycle.slice(1).every((entry) => entry.startsWith("on:"))).toBe(true);
    expect(h.lifecycle[1]).toBe("on:session_start");
    expect(h.metrics.find("gate").at(-1)?.fields).toEqual({
      state: "active",
      reason: "ok",
    });
    expect(h.metrics.find("override").at(-1)?.fields).toEqual({
      state: "installed",
    });
    expect(h.timers.intervals).toHaveLength(1);
    expect(h.timers.intervals[0].ms).toBe(30_000);
    expect(h.ctx.activityListeners).toHaveLength(1);
    expect(h.activateCalls).toHaveLength(1);
    expect(h.ctx.ui.status[0]).toEqual({
      key: "early-compaction",
      text: "EC 대기",
    });
    expect(h.pi.commands.map((command) => command.name)).toContain(
      "early-compaction",
    );
  });

  test("a silent dormant gate installs nothing, starts no timer and makes no UI call", async () => {
    const h = await makeHarness({ gate: { state: "dormant", reason: "mode" } });

    expect(h.activateCalls).toHaveLength(0);
    expect(h.timers.intervals).toHaveLength(0);
    expect(h.ctx.activityListeners).toHaveLength(0);
    expect(h.ctx.ui.status).toHaveLength(0);
    expect(h.ctx.ui.notices).toHaveLength(0);
    expect(h.metrics.find("gate").at(-1)?.fields).toEqual({
      state: "dormant",
      reason: "mode",
    });
  });

  test("a failed override self-test becomes dormant(capability) with one warning", async () => {
    const h = await makeHarness({
      activation: { state: "dormant", reason: "capability" },
    });

    expect(h.activateCalls).toHaveLength(1);
    expect(h.timers.intervals).toHaveLength(0);
    expect(h.metrics.find("gate").at(-1)?.fields).toEqual({
      state: "dormant",
      reason: "capability",
    });
    expect(h.metrics.find("override").at(-1)?.fields).toEqual({
      state: "self-test-failed",
    });
    expect(h.ctx.ui.status.at(-1)?.text).toBe("EC 꺼짐(capability)");
    expect(h.ctx.ui.notices).toHaveLength(1);
    expect(h.ctx.ui.notices[0].type).toBe("warning");
  });
});

describe("job state machine", () => {
  test("EMPTY -> GENERATING -> READY -> APPLYING -> EMPTY", async () => {
    const h = await makeHarness();
    h.cache.stateValue = "cold";
    h.ctx.applyDeferred = true;

    expect(h.handle.getSession()?.phase).toBe("EMPTY");
    const returned = h.pi.callHandler("turn_end", { type: "turn_end" }, h.ctx);
    expect(returned).toBeUndefined();
    expect(h.handle.getSession()?.phase).toBe("GENERATING");
    expect(h.generateCalls).toHaveLength(1);

    await flush();
    expect(h.handle.getSession()?.phase).toBe("READY");
    expect(h.ctx.ui.status.map((entry) => entry.text)).toContain("EC 준비중");
    expect(h.ctx.ui.status.at(-1)?.text).toBe("EC 준비됨 -30k");

    await settle(h);
    expect(h.ctx.applyCalls).toHaveLength(1);
    expect(h.handle.getSession()?.phase).toBe("APPLYING");

    h.ctx.resolveApply({ applied: true, reason: "ok" });
    await flush();
    expect(h.handle.getSession()?.phase).toBe("EMPTY");
    expect(h.ctx.ui.status.at(-1)?.text).toBe("EC 대기");
    expect(h.ctx.ui.notices.at(-1)?.message).toContain("조기 요약 적용");
    expect(lastApply(h)?.result).toBe("ok");
    expect(lastApply(h)?.route).toBe("cold");
  });

  test("one job at a time; generation is never awaited by an event handler", async () => {
    const gen = deferredGenerate();
    const h = await makeHarness({ generate: gen.fn });

    const returned = h.pi.callHandler("turn_end", { type: "turn_end" }, h.ctx);
    expect(returned).toBeUndefined();
    expect(h.generateCalls).toHaveLength(1);
    expect(h.handle.getSession()?.phase).toBe("GENERATING");

    await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
    expect(h.generateCalls).toHaveLength(1);

    await settle(h);
    expect(h.ctx.applyCalls).toHaveLength(0);
    expect(h.handle.getSession()?.phase).toBe("GENERATING");

    gen.resolve(okOutcome());
    await flush();
    expect(h.handle.getSession()?.phase).toBe("READY");

    h.cache.stateValue = "cold";
    await settle(h);
    expect(h.ctx.applyCalls).toHaveLength(1);
  });

  test("generation failure, skip and abort return to EMPTY with a job_end", async () => {
    const cases: Array<{
      outcome: GenerateOutcome;
      outcomeName: string;
      reason: string;
      failures: number;
      footer: string;
    }> = [
      {
        outcome: { status: "failed", reason: "auth" },
        outcomeName: "failed",
        reason: "auth",
        failures: 1,
        footer: "EC 실패(인증)",
      },
      {
        outcome: { status: "skipped", reason: "model-unresolved" },
        outcomeName: "skipped",
        reason: "model-unresolved",
        failures: 0,
        footer: "EC 대기",
      },
      {
        outcome: { status: "aborted" },
        outcomeName: "aborted",
        reason: "aborted",
        failures: 1,
        footer: "EC 실패(중단)",
      },
      {
        outcome: { status: "failed", reason: "empty" },
        outcomeName: "failed",
        reason: "failed",
        failures: 1,
        footer: "EC 실패(오류)",
      },
    ];

    for (const testCase of cases) {
      const h = await makeHarness({ generate: async () => testCase.outcome });
      await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
      await flush();

      expect(h.handle.getSession()?.phase).toBe("EMPTY");
      expect(h.handle.getSession()?.consecutiveFailures).toBe(testCase.failures);
      const jobEnd = h.metrics.find("job_end").at(-1);
      expect(jobEnd?.fields.outcome).toBe(testCase.outcomeName);
      expect(jobEnd?.fields.reason).toBe(testCase.reason);
      expect(footerTexts(h).at(-1)).toBe(testCase.footer);
      if (testCase.outcomeName === "skipped") {
        expect(
          h.ctx.ui.notices.some((notice) =>
            notice.message.includes("model registry"),
          ),
        ).toBe(true);
      }
    }
  });

  test("a truncated summary rewrite retries once as notes in the same slot, then holds rewrites off", async () => {
    let previousSummary = "PREVIOUS SUMMARY";
    const h = await makeHarness({
      policy: { consolidateSummaryTokens: 1 },
      prepare: () => ({ ...preparedSource(), previousSummary }),
      generate: async (input) =>
        input.kind === "rewrite-consolidate"
          ? { status: "failed", reason: "truncated" }
          : okOutcome(),
    });

    await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
    await flush();
    await flush();

    expect(generatedKinds(h)).toEqual(["rewrite-consolidate", "notes"]);
    expect(h.generateCalls[1].source).toBe(h.generateCalls[0].source);
    expect(h.generateCalls[0].concise).toBeUndefined();
    expect(h.generateCalls[1].concise).toBe(true);
    expect(h.handle.getSession()?.phase).toBe("READY");
    expect(h.handle.getSession()?.consecutiveFailures).toBe(0);
    expect(h.metrics.find("job_start").map((entry) => entry.fields.kind)).toEqual([
      "rewrite-consolidate",
      "notes",
    ]);
    expect(
      h.metrics.find("job_end").map((entry) => `${entry.fields.outcome}/${entry.fields.reason}`),
    ).toEqual(["failed/truncated", "ready/ok"]);
    expect(footerTexts(h).slice(-3)).toEqual([
      "EC 준비중",
      "EC 재시도중(잘림)",
      "EC 준비됨 -30k",
    ]);

    // Same-sized summary: the known-truncating rewrite is skipped.
    h.cache.stateValue = "cold";
    await settle(h);
    expect(h.ctx.applyCalls).toHaveLength(1);
    h.ctx.usage.tokens = 80_000;
    await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
    await flush();
    expect(generatedKinds(h)).toEqual(["rewrite-consolidate", "notes", "notes"]);

    // A builtin compaction replaces the summary with a smaller one: rewrites may run again.
    await h.pi.emit(
      "session_before_compact",
      { type: "session_before_compact", reason: "threshold" },
      h.ctx,
    );
    expect(h.handle.getSession()?.phase).toBe("EMPTY");
    h.advance(61_000);
    previousSummary = "S";
    h.ctx.usage.tokens = 95_000;
    await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
    await flush();
    await flush();
    expect(generatedKinds(h)).toEqual([
      "rewrite-consolidate",
      "notes",
      "notes",
      "rewrite-consolidate",
      "notes",
    ]);
  });

  test("a failed notes fallback counts one failure; a first rewrite never falls back", async () => {
    const fallback = await makeHarness({
      policy: { consolidateSummaryTokens: 1 },
      prepare: () => ({ ...preparedSource(), previousSummary: "PREVIOUS SUMMARY" }),
      generate: async () => ({ status: "failed", reason: "truncated" }),
    });
    await fallback.pi.emit("turn_end", { type: "turn_end" }, fallback.ctx);
    await flush();
    await flush();

    expect(generatedKinds(fallback)).toEqual(["rewrite-consolidate", "notes"]);
    expect(fallback.handle.getSession()?.phase).toBe("EMPTY");
    expect(fallback.handle.getSession()?.consecutiveFailures).toBe(1);
    expect(footerTexts(fallback).at(-1)).toBe("EC 실패(잘림)");

    const first = await makeHarness({
      generate: async () => ({ status: "failed", reason: "truncated" }),
    });
    await first.pi.emit("turn_end", { type: "turn_end" }, first.ctx);
    await flush();
    await flush();

    expect(generatedKinds(first)).toEqual(["rewrite-first"]);
    expect(first.handle.getSession()?.consecutiveFailures).toBe(1);
    expect(footerTexts(first).at(-1)).toBe("EC 실패(잘림)");
  });

  test("start jitter delays the generation and the delayed start is re-checked", async () => {
    const h = await makeHarness({
      policy: { startJitterMaxMs: 1_000 },
      random: () => 0.5,
    });

    await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
    expect(h.generateCalls).toHaveLength(0);
    expect(h.timers.timeouts).toHaveLength(1);
    expect(h.timers.timeouts[0].ms).toBe(500);

    h.timers.runTimeouts();
    expect(h.generateCalls).toHaveLength(1);
    await flush();
    expect(h.handle.getSession()?.phase).toBe("READY");
  });

  test("a throw in the generation continuation clears the job and records a discard", async () => {
    const gen = deferredGenerate();
    const h = await makeHarness({ generate: gen.fn });
    await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
    expect(h.handle.getSession()?.phase).toBe("GENERATING");

    h.ctx.branchError = true;
    gen.resolve(okOutcome());
    await flush();

    expect(h.handle.getSession()?.phase).toBe("EMPTY");
    expect(lastDiscard(h)?.reason).toBe("stale");
    expect(h.ctx.applyCalls).toHaveLength(0);
  });

  test("threshold_cross is recorded once per crossing", async () => {
    const h = await makeHarness();
    h.ctx.usage.tokens = 61_000;

    await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
    await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
    expect(h.metrics.find("threshold_cross")).toHaveLength(1);

    h.ctx.usage.tokens = 59_000;
    await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
    h.ctx.usage.tokens = 61_000;
    await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
    expect(h.metrics.find("threshold_cross")).toHaveLength(2);
  });
});

describe("apply", () => {
  test("apply options carry the warm anchor and expectedRevision and no signal", async () => {
    const h = await makeHarness();
    h.cache.stateValue = "cold";
    h.ctx.revision = 42;
    await startReady(h);
    await settle(h);

    expect(h.ctx.applyCalls).toHaveLength(1);
    const options = h.ctx.applyCalls[0].options;
    expect(options).toEqual({
      reason: "extension",
      expectedRevision: 42,
      expectedWarmAnchor: {
        firstKeptEntryId: "u2",
        prefixEntryIds: ["u1", "a1"],
        latestCompactionEntryId: null,
      },
    });
    expect(Object.keys(options).sort()).toEqual([
      "expectedRevision",
      "expectedWarmAnchor",
      "reason",
    ]);
    expect("signal" in options).toBe(false);
  });

  test("a stale or rejected apply discards and starts a cooldown", async () => {
    for (const outcome of ["stale", "rejected"] as const) {
      const h = await makeHarness();
      h.cache.stateValue = "cold";
      h.ctx.applyOutcome = outcome;
      await startReady(h);
      await settle(h);

      const snapshot = h.handle.getSession();
      expect(snapshot?.phase).toBe("EMPTY");
      expect(snapshot?.consecutiveFailures).toBe(1);
      expect(snapshot?.cooldownUntil).toBe(BASE_NOW + 60_000);
      expect(lastApply(h)?.result).toBe(outcome);
      expect(lastDiscard(h)?.reason).toBe(
        outcome === "stale" ? "stale" : "apply-rejected",
      );
    }
  });

  test("agent_settled applies the boundary route after a normal run", async () => {
    const h = await makeHarness();
    h.cache.stateValue = "warm";
    await startReady(h);
    await h.pi.emit(
      "agent_end",
      {
        type: "agent_end",
        messages: [{ role: "assistant", stopReason: "stop" }],
        aborted: false,
        willRetry: false,
      },
      h.ctx,
    );
    await settle(h);

    expect(h.ctx.applyCalls).toHaveLength(1);
    expect(lastApply(h)?.route).toBe("boundary");
    expect(lastApply(h)?.site).toBe("agent_settled");
  });

  test("an own rejected session_compact during APPLYING is not recorded as builtin", async () => {
    const h = await makeHarness();
    h.cache.stateValue = "cold";
    h.ctx.applyDeferred = true;
    await startReady(h);
    await settle(h);
    expect(h.handle.getSession()?.phase).toBe("APPLYING");

    await h.pi.emit(
      "session_compact",
      {
        type: "session_compact",
        accepted: false,
        reason: "extension",
        requestId: "r1",
      },
      h.ctx,
    );
    expect(h.metrics.find("builtin_compact")).toHaveLength(0);
    expect(h.metrics.find("discard")).toHaveLength(0);

    h.ctx.resolveApply({ applied: false, reason: "rejected" });
    await flush();
    expect(lastApply(h)?.result).toBe("rejected");
    expect(lastDiscard(h)?.reason).toBe("apply-rejected");
    expect(h.handle.getSession()?.phase).toBe("EMPTY");
  });

  test("an aborted run does not earn the boundary route", async () => {
    const h = await makeHarness();
    h.cache.stateValue = "warm";
    await startReady(h);
    await h.pi.emit(
      "agent_end",
      {
        type: "agent_end",
        messages: [{ role: "assistant", stopReason: "stop" }],
        aborted: true,
        willRetry: false,
      },
      h.ctx,
    );
    await settle(h);

    expect(h.ctx.applyCalls).toHaveLength(0);
    expect(h.handle.getSession()?.phase).toBe("READY");
  });

  test("the idle timer applies cold/threshold only and respects the draft hold", async () => {
    const h = await makeHarness();
    h.cache.stateValue = "cold";
    await startReady(h);

    h.ctx.emitActivity("draft");
    h.timers.runIntervals();
    await flush();
    expect(h.ctx.applyCalls).toHaveLength(0);

    h.advance(30_001);
    h.timers.runIntervals();
    await flush();
    expect(h.ctx.applyCalls).toHaveLength(1);
    expect(lastApply(h)?.route).toBe("cold");
    expect(lastApply(h)?.site).toBe("timer");
  });

  test("the idle timer does not apply a boundary route", async () => {
    const h = await makeHarness();
    h.cache.stateValue = "warm";
    await startReady(h);
    await h.pi.emit(
      "agent_end",
      {
        type: "agent_end",
        messages: [{ role: "assistant", stopReason: "stop" }],
        aborted: false,
        willRetry: false,
      },
      h.ctx,
    );

    h.timers.runIntervals();
    await flush();
    expect(h.ctx.applyCalls).toHaveLength(0);
    expect(h.handle.getSession()?.phase).toBe("READY");
  });

  test("compacting and pending messages block the apply", async () => {
    const h = await makeHarness();
    h.cache.stateValue = "cold";
    await startReady(h);

    h.ctx.compacting = true;
    await settle(h);
    expect(h.ctx.applyCalls).toHaveLength(0);
    expect(h.handle.getSession()?.phase).toBe("READY");

    h.ctx.compacting = false;
    h.ctx.pending = true;
    await settle(h);
    expect(h.ctx.applyCalls).toHaveLength(0);
    expect(h.handle.getSession()?.phase).toBe("READY");
  });

  test("no apply while the session is not idle", async () => {
    const h = await makeHarness();
    h.cache.stateValue = "cold";
    await startReady(h);
    h.ctx.idle = false;

    await settle(h);
    expect(h.ctx.applyCalls).toHaveLength(0);
    expect(h.handle.getSession()?.phase).toBe("READY");
  });

  test("the input seam uses the submitted prompt tokens for the threshold", async () => {
    const h = await makeHarness();
    h.cache.stateValue = "unknown";
    await startReady(h, 59_000);

    h.ctx.emitActivity("prompt");
    await h.pi.emit(
      "input",
      {
        type: "input",
        inputId: "i1",
        text: "hi",
        source: "interactive",
      },
      h.ctx,
    );
    expect(h.ctx.applyCalls).toHaveLength(0);

    const longPrompt = "x".repeat(8_000);
    expect(estimatePromptTokens(longPrompt)).toBeGreaterThan(1_000);
    await h.pi.emit(
      "input",
      {
        type: "input",
        inputId: "i2",
        text: longPrompt,
        source: "interactive",
      },
      h.ctx,
    );

    expect(h.ctx.applyCalls).toHaveLength(1);
    expect(lastApply(h)?.route).toBe("threshold");
    expect(lastApply(h)?.site).toBe("input");
  });
});

describe("discard paths", () => {
  test("a foreign session_compact during GENERATING aborts and no apply follows", async () => {
    const gen = deferredGenerate();
    const h = await makeHarness({ generate: gen.fn });
    await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
    expect(h.handle.getSession()?.phase).toBe("GENERATING");
    const signal = h.generateCalls[0].signal;
    expect(signal).toBeDefined();

    await h.pi.emit(
      "session_compact",
      {
        type: "session_compact",
        accepted: true,
        reason: "threshold",
        requestId: "r1",
        compactionEntry: {
          id: "c1",
          summary: "S",
          tokensBefore: 40_000,
          details: {
            structuralYield: { savedTokens: 10_000, savingsRatio: 0.25 },
          },
        },
      },
      h.ctx,
    );

    expect(signal?.aborted).toBe(true);
    expect(h.handle.getSession()?.phase).toBe("EMPTY");
    expect(h.metrics.find("builtin_compact")).toHaveLength(1);
    expect(lastDiscard(h)?.reason).toBe("builtin-compact");

    gen.resolve(okOutcome());
    await flush();
    expect(h.ctx.applyCalls).toHaveLength(0);
  });

  test("session_before_compact, session_tree and model_select discard a READY job", async () => {
    const cases: Array<{ event: string; payload: unknown; reason: string }> = [
      {
        event: "session_before_compact",
        payload: { type: "session_before_compact", reason: "threshold" },
        reason: "session-before-compact",
      },
      {
        event: "session_tree",
        payload: { type: "session_tree", newLeafId: null, oldLeafId: null },
        reason: "session-tree",
      },
      {
        event: "model_select",
        payload: { type: "model_select", model: MODEL, source: "set" },
        reason: "model-select",
      },
    ];

    for (const testCase of cases) {
      const h = await makeHarness();
      h.cache.stateValue = "cold";
      await startReady(h);
      await h.pi.emit(testCase.event, testCase.payload, h.ctx);

      expect(h.handle.getSession()?.phase).toBe("EMPTY");
      expect(lastDiscard(h)?.reason).toBe(testCase.reason);
      expect(h.ctx.applyCalls).toHaveLength(0);
    }
  });

  test("session_before_compact always returns undefined", async () => {
    const h = await makeHarness();
    const result = await h.pi.emit(
      "session_before_compact",
      { type: "session_before_compact", reason: "threshold" },
      h.ctx,
    );
    expect(result).toBeUndefined();
  });

  test("a context_edit after READY discards before apply", async () => {
    const h = await makeHarness();
    h.cache.stateValue = "cold";
    await startReady(h);
    h.ctx.branch.push({
      id: "e5",
      parentId: "a2",
      timestamp: TIMESTAMP,
      type: "context_edit",
      targetId: "u1",
      replacement: null,
    } as unknown as SessionEntry);

    await settle(h);
    expect(h.ctx.applyCalls).toHaveLength(0);
    expect(lastDiscard(h)?.reason).toBe("context-edit");
    expect(h.handle.getSession()?.phase).toBe("EMPTY");
  });

  test("a READY anchor replaced with a checkpoint cannot commit even with the same ID", async () => {
    const h = await makeHarness();
    h.cache.stateValue = "cold";
    await startReady(h);
    h.ctx.branch[2] = { type: "custom", customType: "compaction.agent-checkpoint",
      id: "u2", parentId: "a1", timestamp: TIMESTAMP };
    await settle(h);
    expect(h.ctx.applyCalls).toHaveLength(0);
    expect(lastDiscard(h)?.reason).toBe("missing-visible-message");
    expect(h.handle.getSession()?.phase).toBe("EMPTY");
    expect(await h.pi.emit("session_before_compact", {}, h.ctx)).toBeUndefined();
  });

  test("a result appended across a READY cut discards the warm summary", async () => {
    const h = await makeHarness();
    h.cache.stateValue = "cold";
    const call = h.ctx.branch[1];
    if (call.type !== "message" || call.message.role !== "assistant") throw new Error("expected assistant");
    call.message.content.push({ type: "toolCall", name: "read", arguments: {}, id: "late" });
    await startReady(h);
    h.ctx.branch.push({
      type: "message", id: "late-result", parentId: "a2", timestamp: TIMESTAMP,
      message: { role: "toolResult", toolCallId: "late", toolName: "read", content: [], isError: false, timestamp: 0 },
    });
    await settle(h);
    expect(h.ctx.applyCalls).toHaveLength(0);
    expect(lastDiscard(h)?.reason).toBe("split-tool-pair");
    expect(h.handle.getSession()?.phase).toBe("EMPTY");
  });

  test("a rewritten prefix is a fingerprint mismatch", async () => {
    const h = await makeHarness();
    h.cache.stateValue = "cold";
    await startReady(h);
    const target = h.ctx.branch[0] as unknown as {
      message: { content: Array<{ text: string }> };
    };
    target.message.content[0].text = "rewritten prefix";

    await settle(h);
    expect(h.ctx.applyCalls).toHaveLength(0);
    expect(lastDiscard(h)?.reason).toBe("fingerprint-mismatch");
  });

  test("READY staleness discards before apply", async () => {
    const h = await makeHarness();
    h.cache.stateValue = "cold";
    await startReady(h);
    h.ctx.usage.tokens = 60_001;

    await settle(h);
    expect(h.ctx.applyCalls).toHaveLength(0);
    expect(lastDiscard(h)?.reason).toBe("stale");
  });

  test("retired timers and continuations do nothing", async () => {
    const gen = deferredGenerate();
    const h = await makeHarness({ generate: gen.fn });
    await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
    expect(h.handle.getSession()?.phase).toBe("GENERATING");

    await h.pi.emit(
      "session_shutdown",
      { type: "session_shutdown", reason: "reload" },
      h.ctx,
    );
    const countAfterShutdown = h.metrics.events.length;
    expect(h.timers.intervals[0]?.cleared).toBe(true);
    expect(h.ctx.activityUnsubscribed).toBe(true);
    expect(h.deactivateCalls).toHaveLength(1);
    expect(h.metrics.closed).toBe(true);
    expect(h.ctx.ui.status.at(-1)?.text).toBeUndefined();

    // Even if a stale timer callback is invoked directly, it is fenced.
    h.timers.intervals[0]?.cb();
    gen.resolve(okOutcome());
    await flush();

    expect(h.metrics.events.length).toBe(countAfterShutdown);
    expect(h.ctx.applyCalls).toHaveLength(0);
  });
});

describe("compaction bookkeeping", () => {
  test("lastYield mirrors accepted structuralYield and T follows it", async () => {
    const h = await makeHarness();

    await h.pi.emit(
      "session_compact",
      {
        type: "session_compact",
        accepted: true,
        reason: "threshold",
        requestId: "r1",
        compactionEntry: {
          id: "c1",
          summary: "S",
          tokensBefore: 80_000,
          details: {
            structuralYield: { savedTokens: 45_000, savingsRatio: 0.5625 },
          },
        },
      },
      h.ctx,
    );
    expect(h.handle.getSession()?.lastYield).toEqual({
      savedTokens: 45_000,
      tokensBefore: 80_000,
    });

    h.ctx.usage.tokens = 56_000;
    await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
    const crossings = h.metrics.find("threshold_cross");
    expect(
      crossings.some(
        (crossing) =>
          crossing.fields.U === 56_000 && crossing.fields.T === 55_000,
      ),
    ).toBe(true);

    // A compaction without structuralYield leaves lastYield unchanged.
    await h.pi.emit(
      "session_compact",
      {
        type: "session_compact",
        accepted: true,
        reason: "threshold",
        requestId: "r2",
        compactionEntry: { id: "c2", summary: "S2", tokensBefore: 40_000 },
      },
      h.ctx,
    );
    expect(h.handle.getSession()?.lastYield).toEqual({
      savedTokens: 45_000,
      tokensBefore: 80_000,
    });
    expect(h.metrics.find("builtin_compact")).toHaveLength(2);

    // Rejected foreign compactions are still recorded.
    await h.pi.emit(
      "session_compact",
      {
        type: "session_compact",
        accepted: false,
        reason: "manual",
        requestId: "r3",
      },
      h.ctx,
    );
    const builtin = h.metrics.find("builtin_compact");
    expect(builtin).toHaveLength(3);
    expect(builtin[2].fields.tokensBefore).toBe(0);
    expect(builtin[2].fields.compactionEntryId).toBe("");
  });

  test("next_usage is recorded for the first provider usage after a compaction", async () => {
    const h = await makeHarness();
    await h.pi.emit(
      "session_compact",
      {
        type: "session_compact",
        accepted: true,
        reason: "threshold",
        requestId: "r1",
        compactionEntry: {
          id: "c1",
          summary: "S",
          tokensBefore: 40_000,
          details: {
            structuralYield: { savedTokens: 10_000, savingsRatio: 0.25 },
          },
        },
      },
      h.ctx,
    );

    const usageMessage = {
      role: "assistant",
      content: [{ type: "text", text: "x" }],
      usage: {
        input: 11,
        output: 2,
        cacheRead: 7,
        cacheWrite: 3,
        totalTokens: 23,
        cost: {
          input: 0,
          output: 0,
          cacheRead: 0,
          cacheWrite: 0,
          total: 0,
        },
      },
      stopReason: "stop",
      timestamp: 0,
    };
    const systemHash = createHash("sha256")
      .update(SYSTEM_PROMPT)
      .digest("hex")
      .slice(0, 12);

    await h.pi.emit(
      "message_end",
      { type: "message_end", message: usageMessage },
      h.ctx,
    );
    const first = h.metrics.find("next_usage");
    expect(first).toHaveLength(1);
    expect(first[0].fields).toEqual({
      input: 11,
      cacheRead: 7,
      cacheWrite: 3,
      systemHash,
    });

    await h.pi.emit(
      "message_end",
      { type: "message_end", message: usageMessage },
      h.ctx,
    );
    expect(h.metrics.find("next_usage")).toHaveLength(1);
  });

  test("before_provider_request forwards and always returns undefined", async () => {
    const h = await makeHarness();
    const result = await h.pi.emit(
      "before_provider_request",
      {
        type: "before_provider_request",
        payload: { messages: [] },
        model: MODEL,
      },
      h.ctx,
    );

    expect(result).toBeUndefined();
    expect(h.cache.lastRequest?.payload).toEqual({ messages: [] });
    expect(h.cache.calls).toContain("request");
  });
});

test("the real ExtensionContext fits the handlers' JobContext", () => {
  expect(typeof acceptsRealExtensionContext).toBe("function");
});

test("notes+manifest mode passes manifest=true while plain notes omits it", async () => {
  const am = await makeHarness({
    config: { mode: "notes+manifest", manifest: true, manifestMaxChars: 4_000, policy: DEFAULTS, allowRpcInteractive: false },
  });
  await am.pi.emit("turn_end", { type: "turn_end" }, am.ctx);
  await flush();
  expect(am.generateCalls).toHaveLength(1);
  expect(am.generateCalls[0]!.manifest).toBe(true);
  expect(am.generateCalls[0]!.manifestMaxChars).toBe(4_000);

  const plain = await makeHarness({
    config: makeConfig("notes", {}),
  });
  await plain.pi.emit("turn_end", { type: "turn_end" }, plain.ctx);
  await flush();
  expect(plain.generateCalls).toHaveLength(1);
  expect("manifest" in plain.generateCalls[0]!).toBe(false);
});

describe("usage: 0 / absent conservative fallback", () => {
  function makeToolBurstBranch(charsPerTurn: number, turns: number): SessionEntry[] {
    const entries: SessionEntry[] = [];
    let parentId: string | null = null;
    const push = (id: string, msg: Record<string, unknown>) => {
      entries.push({
        id,
        parentId,
        timestamp: TIMESTAMP,
        type: "message",
        message: msg,
      } as unknown as SessionEntry);
      parentId = id;
    };
    push("u0", { role: "user", content: [{ type: "text", text: "investigate huge files" }], timestamp: 0 });
    for (let i = 0; i < turns; i++) {
      push(`a-${i}`, {
        role: "assistant",
        content: [
          { type: "toolCall", id: `call-${i}`, name: "read", arguments: { path: `chunk-${i}.js` } },
        ],
        stopReason: "toolUse",
        usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0 },
        timestamp: 0,
      });
      push(`tr-${i}`, {
        role: "toolResult",
        toolCallId: `call-${i}`,
        toolName: "read",
        content: [{ type: "text", text: "x".repeat(charsPerTurn) }],
        isError: false,
        timestamp: 0,
      });
    }
    push("a-last", {
      role: "assistant",
      content: [{ type: "text", text: "continuing" }],
      stopReason: "stop",
      usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0 },
      timestamp: 0,
    });
    return entries;
  }

  function appendToolBurstTurns(
    entries: SessionEntry[],
    charsPerTurn: number,
    startIndex: number,
    extraTurns: number,
  ): SessionEntry[] {
    const next = [...entries];
    let parentId = next[next.length - 1]?.id ?? null;
    for (let i = startIndex; i < startIndex + extraTurns; i++) {
      const aId = `a-extra-${i}`;
      next.push({
        id: aId,
        parentId,
        timestamp: TIMESTAMP,
        type: "message",
        message: {
          role: "assistant",
          content: [
            { type: "toolCall", id: `call-extra-${i}`, name: "read", arguments: { path: `chunk-${i}.js` } },
          ],
          stopReason: "toolUse",
          usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0 },
          timestamp: 0,
        },
      } as unknown as SessionEntry);
      parentId = aId;
      const trId = `tr-extra-${i}`;
      next.push({
        id: trId,
        parentId,
        timestamp: TIMESTAMP,
        type: "message",
        message: {
          role: "toolResult",
          toolCallId: `call-extra-${i}`,
          toolName: "read",
          content: [{ type: "text", text: "x".repeat(charsPerTurn) }],
          isError: false,
          timestamp: 0,
        },
      } as unknown as SessionEntry);
      parentId = trId;
    }
    return next;
  }

  test("intermediate usage: 0 bursts trigger preparation and threshold compaction before 1M window is exceeded", async () => {
    const h = await makeHarness({
      config: makeConfig("notes", { startJitterMaxMs: 0 }),
      prepare: prepareSource,
    });
    h.ctx.usage = { tokens: 0, contextWindow: 1_000_000 };
    // Start burst at ~450K tokens (>= 0.40 * 1M = 400K, < 0.80 * 1M = 800K)
    h.ctx.branch = makeToolBurstBranch(30_000, 15);
    h.ctx.revision += 1;
    await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
    await flush();

    expect(h.generateCalls).toHaveLength(1);
    expect(h.handle.getSession()?.phase).toBe("READY");
    expect(h.metrics.find("threshold_cross")).toHaveLength(0);

    // Discard stale READY from 450K on jump to ~750K, advance past cooldown, prepare fresh at ~750K
    h.ctx.branch = makeToolBurstBranch(30_000, 25);
    h.ctx.revision += 1;
    await h.pi.emit("agent_settled", { type: "agent_settled" }, h.ctx);
    await flush();
    expect(h.handle.getSession()?.phase).toBe("EMPTY");

    h.advance(65_000);
    await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
    await flush();
    expect(h.handle.getSession()?.phase).toBe("READY");

    // Append +60K tokens (within 100K stale allowance) -> ~810K >= 800K threshold, < 1M
    h.ctx.branch = appendToolBurstTurns(h.ctx.branch, 30_000, 0, 2);
    h.ctx.revision += 1;
    await h.pi.emit("agent_settled", { type: "agent_settled" }, h.ctx);
    await flush();

    expect(h.metrics.find("threshold_cross")).toHaveLength(1);
    expect(h.metrics.find("threshold_cross")[0]!.fields.U).toBeGreaterThanOrEqual(800_000);
    expect(h.metrics.find("threshold_cross")[0]!.fields.U).toBeLessThan(1_000_000);
    expect(h.ctx.applyCalls).toHaveLength(1);
    expect(lastApply(h)?.route).toBe("threshold");
  });

  test("stale positive usage followed by intermediate usage: 0 message_end/payload burst still triggers compaction", async () => {
    const h = await makeHarness({
      config: makeConfig("notes", { startJitterMaxMs: 0 }),
      prepare: prepareSource,
    });
    // Host stuck reporting Turn 1's 2,000 tokens while agy.exe acp emits usage: 0 intermediate tool turns.
    h.ctx.usage = { tokens: 2_000, contextWindow: 1_000_000 };
    h.ctx.branch = makeToolBurstBranch(30_000, 25);
    h.ctx.revision += 1;

    await h.pi.emit(
      "before_provider_request",
      {
        type: "before_provider_request",
        payload: {
          systemPrompt: "sys",
          messages: h.ctx.branch.map((e) => (e as { message: unknown }).message),
        },
        model: MODEL,
      },
      h.ctx,
    );
    await h.pi.emit(
      "message_end",
      {
        type: "message_end",
        message: {
          role: "assistant",
          content: [{ type: "toolCall", id: "c1", name: "read", arguments: { path: "big.js" } }],
          stopReason: "toolUse",
          usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0 },
        },
      },
      h.ctx,
    );
    await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
    await flush();

    expect(h.generateCalls).toHaveLength(1);
    expect(h.handle.getSession()?.phase).toBe("READY");

    // Grow payload across 0.80 * 1M threshold (+60K, within 100K allowance) while host usage stays stuck at 2,000
    h.ctx.branch = appendToolBurstTurns(h.ctx.branch, 30_000, 0, 2);
    h.ctx.revision += 1;
    await h.pi.emit(
      "before_provider_request",
      {
        type: "before_provider_request",
        payload: {
          systemPrompt: "sys",
          messages: h.ctx.branch.map((e) => (e as { message: unknown }).message),
        },
        model: MODEL,
      },
      h.ctx,
    );
    await h.pi.emit("agent_settled", { type: "agent_settled" }, h.ctx);
    await flush();

    expect(h.ctx.applyCalls).toHaveLength(1);
    expect(lastApply(h)?.route).toBe("threshold");
  });

  test("real usage present keeps thresholds unchanged and resets fallback after real usage returns", async () => {
    const h = await makeHarness({
      config: makeConfig("notes", { startJitterMaxMs: 0 }),
      prepare: prepareSource,
    });
    // Real usage just below 0.40 * 100K start ratio: must not start.
    h.ctx.usage = { tokens: 39_999, contextWindow: 100_000 };
    await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
    await flush();
    expect(h.generateCalls).toHaveLength(0);

    // Saw one usage: 0 turn, then real usage > 0 arrived on message_end -> resets fallback,
    // so 59,999 (< 60,000 threshold on 100K window) does not falsely cross threshold.
    h.ctx.branch = makeToolBurstBranch(12_000, 20);
    h.ctx.revision += 1;
    await h.pi.emit(
      "message_end",
      {
        type: "message_end",
        message: { role: "assistant", content: [], stopReason: "toolUse" },
      },
      h.ctx,
    );
    await h.pi.emit(
      "message_end",
      {
        type: "message_end",
        message: {
          role: "assistant",
          content: [{ type: "text", text: "ok" }],
          stopReason: "stop",
          usage: { input: 59_999, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 60_009 },
        },
      },
      h.ctx,
    );
    h.ctx.usage = { tokens: 59_999, contextWindow: 100_000 };
    await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
    await flush();

    expect(h.metrics.find("threshold_cross")).toHaveLength(0);
    expect(h.generateCalls).toHaveLength(1);

    h.ctx.usage = { tokens: 60_000, contextWindow: 100_000 };
    await h.pi.emit("agent_settled", { type: "agent_settled" }, h.ctx);
    await flush();
    expect(h.metrics.find("threshold_cross")).toHaveLength(1);
    expect(h.metrics.find("threshold_cross")[0]!.fields.U).toBe(60_000);
  });

  test("small contexts with usage: 0 / absent do not prematurely start or compact", async () => {
    const h = await makeHarness({
      config: makeConfig("notes", { startJitterMaxMs: 0 }),
      prepare: prepareSource,
    });
    h.ctx.usage = { tokens: null, contextWindow: 1_000_000 };
    h.ctx.branch = makeToolBurstBranch(2_000, 4);

    await h.pi.emit(
      "message_end",
      {
        type: "message_end",
        message: {
          role: "assistant",
          content: [{ type: "text", text: "small reply" }],
          stopReason: "stop",
          usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0 },
        },
      },
      h.ctx,
    );
    await h.pi.emit("turn_end", { type: "turn_end" }, h.ctx);
    await h.pi.emit("agent_settled", { type: "agent_settled" }, h.ctx);
    await flush();

    expect(h.generateCalls).toHaveLength(0);
    expect(h.ctx.applyCalls).toHaveLength(0);
    expect(h.metrics.find("threshold_cross")).toHaveLength(0);
    expect(h.handle.getSession()?.phase).toBe("EMPTY");
  });
});
