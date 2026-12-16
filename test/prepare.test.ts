import { describe, expect, test } from "bun:test";
import { installedCompaction } from "./installed-compaction";
import {
  DEFAULT_COMPACTION_SETTINGS,
  type SessionEntry,
} from "@code-yeongyu/senpi";
import { computeEffectiveKeepRecentTokens } from "../src/policy";
import {
  estimateConservativeBranchTokens,
  estimateConservativeMessageTokens,
  estimateConservativePayloadTokens,
  prepareSource,
  type PrepareSettings,
} from "../src/prepare";

interface ReferencePreparation {
  firstKeptEntryId: string;
  messagesToSummarize: unknown[];
  turnPrefixMessages: unknown[];
  isSplitTurn: boolean;
  tokensBefore: number;
  previousSummary?: string;
}

const prepareCompaction = installedCompaction.prepareCompaction as (
  entries: SessionEntry[],
  settings: unknown,
  forceProgress?: boolean,
  allowSummaryOnly?: boolean,
) => ReferencePreparation | undefined;
const getSessionContextEntryId = installedCompaction.getSessionContextEntryId as (
  message: unknown,
) => string | undefined;

const TIMESTAMP = new Date(0).toISOString();
let entryCounter = 0;

/** A synthetic linear session branch with a valid parent chain. */
class Branch {
  readonly entries: SessionEntry[] = [];

  private push<T extends SessionEntry>(body: Record<string, unknown>): T {
    const parentId = this.entries.length > 0 ? this.entries[this.entries.length - 1].id : null;
    const entry = {
      id: `e${++entryCounter}`,
      parentId,
      timestamp: TIMESTAMP,
      ...body,
    } as unknown as T;
    this.entries.push(entry);
    return entry;
  }

  user(text: string): SessionEntry {
    return this.push({
      type: "message",
      message: { role: "user", content: [{ type: "text", text }], timestamp: 0 },
    });
  }

  assistant(text: string): SessionEntry {
    return this.push({
      type: "message",
      message: {
        role: "assistant",
        content: [{ type: "text", text }],
        stopReason: "stop",
        timestamp: 0,
      },
    });
  }

  assistantToolCall(text: string, callId: string): SessionEntry {
    return this.push({
      type: "message",
      message: {
        role: "assistant",
        content: [
          { type: "text", text },
          { type: "toolCall", id: callId, name: "read", arguments: { path: "README.md" } },
        ],
        stopReason: "toolUse",
        timestamp: 0,
      },
    });
  }

  toolResult(text: string, callId: string): SessionEntry {
    return this.push({
      type: "message",
      message: {
        role: "toolResult",
        toolCallId: callId,
        toolName: "read",
        content: [{ type: "text", text }],
        isError: false,
        timestamp: 0,
      },
    });
  }

  customMessage(customType: string, text: string): SessionEntry {
    return this.push({
      type: "custom_message",
      customType,
      content: [{ type: "text", text }],
      display: false,
    });
  }

  contextEdit(targetId: string, replacement: null | { content: unknown }): SessionEntry {
    return this.push({ type: "context_edit", targetId, replacement });
  }

  branchSummary(summary: string, fromId: string): SessionEntry {
    return this.push({ type: "branch_summary", fromId, summary });
  }

  compaction(summary: string, firstKeptEntryId: string): SessionEntry {
    return this.push({ type: "compaction", summary, firstKeptEntryId, tokensBefore: 1 });
  }
}

interface CaseOptions {
  contextWindow?: number;
  thresholdRatio?: number;
  keepRecentTokens: number;
}

function messageIds(messages: readonly unknown[]): Array<string | undefined> {
  return messages.map((message) => getSessionContextEntryId(message));
}

function expectParity(branch: Branch, options: CaseOptions, visibleBoundary?: SessionEntry) {
  const contextWindow = options.contextWindow ?? 200_000;
  const thresholdRatio = options.thresholdRatio ?? 0.7;
  const keepRecentEff = computeEffectiveKeepRecentTokens(
    options.keepRecentTokens,
    contextWindow,
    thresholdRatio,
  );
  const settings: PrepareSettings = {
    keepRecentTokens: options.keepRecentTokens,
    reserveTokens: 16_384,
  };

  const prepared = prepareSource({
    branchEntries: branch.entries,
    contextWindow,
    thresholdRatio,
    settings,
  });
  const reference = prepareCompaction(branch.entries, {
    ...DEFAULT_COMPACTION_SETTINGS,
    keepRecentTokens: keepRecentEff,
  });

  expect(prepared).not.toBeNull();
  expect(reference).toBeDefined();
  const ours = prepared!;
  const theirs = reference!;
  const referenceMessages = [...theirs.messagesToSummarize, ...theirs.turnPrefixMessages];
  const ids = messageIds(referenceMessages);

  expect(ours.keepRecentEff).toBe(keepRecentEff);
  expect(ours.firstKeptEntryId).toBe(visibleBoundary?.id ?? theirs.firstKeptEntryId);
  expect(ours.previousSummary).toBe(theirs.previousSummary);
  expect(ours.isSplitTurn).toBe(theirs.isSplitTurn);
  expect(ours.spanMessages as unknown[]).toEqual(referenceMessages);
  expect(messageIds(ours.spanMessages)).toEqual(ids);
  expect(ours.firstSpanEntryId).toBe(ids[0]!);
  expect(ours.lastSpanEntryId).toBe(ids[ids.length - 1]!);
  expect(ours.tokensBefore).toBeGreaterThan(0);

  return { ours, theirs, keepRecentEff, ids };
}

describe("prepareSource", () => {
  test("checkpoint-only and orphaned tool suffixes return diagnostics instead of a warm cut", () => {
    for (const problem of ["missing-visible-message", "split-tool-pair"] as const) {
      const branch = new Branch();
      branch.entries.push({ type: "custom", customType: "compaction.agent-checkpoint",
        id: "checkpoint", parentId: null, timestamp: TIMESTAMP });
      if (problem === "split-tool-pair") {
        branch.user("history".repeat(1_000));
        branch.assistantToolCall("old call", "split");
        branch.user("retained".repeat(1_000));
        branch.toolResult("result", "split");
      }
      const reasons: string[] = [];
      const prepared = prepareSource({
        branchEntries: branch.entries, contextWindow: 200_000, thresholdRatio: 0.7,
        settings: { keepRecentTokens: 100, reserveTokens: 16_384 },
        onUnsafeCut: reason => reasons.push(reason),
      });
      expect(prepared).toBeNull();
      expect(reasons).toEqual([problem]);
    }
  });

  test("keeps a trailing tool result with the preceding tool call", () => {
    const branch = new Branch();
    branch.user("u".repeat(800));
    branch.assistant("a".repeat(800));
    branch.user("u".repeat(800));
    branch.assistant("a".repeat(800));
    branch.user("u".repeat(800));
    branch.assistant("a".repeat(800));
    branch.user("u".repeat(800));
    const toolCall = branch.assistantToolCall("call".repeat(200), "call-1");
    branch.toolResult("r".repeat(8_000), "call-1");

    const { ours, theirs } = expectParity(branch, { keepRecentTokens: 2_000 });
    expect(ours.firstKeptEntryId).toBe(toolCall.id);
    expect(theirs.isSplitTurn).toBe(true);
  });

  test("flattens a split turn into one span", () => {
    const branch = new Branch();
    for (let i = 0; i < 4; i++) {
      branch.user(`history-u-${i}-${"u".repeat(800)}`);
      branch.assistant(`history-a-${i}-${"a".repeat(800)}`);
    }
    branch.user("u".repeat(400));
    branch.assistantToolCall("c".repeat(4_000), "call-2");
    branch.toolResult("r".repeat(4_000), "call-2");
    const kept = branch.assistant("a".repeat(4_000));

    const { ours, theirs } = expectParity(branch, { keepRecentTokens: 2_000 });
    expect(ours.isSplitTurn).toBe(true);
    expect(theirs.isSplitTurn).toBe(true);
    expect(ours.firstKeptEntryId).toBe(kept.id);
  });

  test("reuses the previous summary and starts after its kept boundary", () => {
    const branch = new Branch();
    branch.user("u".repeat(2_000));
    branch.assistant("a".repeat(2_000));
    const retained = branch.user("u".repeat(2_000));
    branch.assistant("a".repeat(2_000));
    branch.compaction("Previous summary kept verbatim.", retained.id);
    branch.user("u".repeat(2_000));
    branch.assistant("a".repeat(2_000));
    branch.user("u".repeat(2_000));
    branch.assistant("a".repeat(2_000));

    const { ours, theirs } = expectParity(branch, { keepRecentTokens: 2_000 });
    expect(ours.previousSummary).toBe("Previous summary kept verbatim.");
    expect(theirs.previousSummary).toBe("Previous summary kept verbatim.");
  });

  test("includes a branch summary in the span", () => {
    const branch = new Branch();
    branch.user("u".repeat(2_000));
    const prior = branch.assistant("a".repeat(2_000));
    const summaryEntry = branch.branchSummary("s".repeat(2_000), prior.id);
    branch.user("u".repeat(2_000));
    branch.assistant("a".repeat(2_000));
    branch.user("u".repeat(2_000));
    branch.assistant("a".repeat(2_000));

    const { ours, ids } = expectParity(branch, { keepRecentTokens: 2_000 });
    expect(ids).toContain(summaryEntry.id);
    expect(ours.isSplitTurn).toBe(false);
  });

  test("advances stock metadata cuts without changing the summarized message span", () => {
    const branch = new Branch();
    const first = branch.user("u".repeat(2_000));
    const omitted = branch.customMessage("fixture.omitted", "o".repeat(2_000));
    const reply = branch.assistant("a".repeat(2_000));
    const edit = branch.contextEdit(omitted.id, null);
    const visible = branch.user("u".repeat(2_000));
    branch.assistant("a".repeat(2_000));
    branch.user("u".repeat(2_000));
    branch.assistant("a".repeat(2_000));

    const pinned = expectParity(branch, { keepRecentTokens: 5_200 }, visible);
    expect(pinned.theirs.firstKeptEntryId).toBe(edit.id);
    expect(pinned.ids).toEqual([first.id, reply.id]);

    // A short brief still lands at the omitted message boundary.
    if (first.type !== "message" || first.message.role !== "user") throw new Error("expected user");
    first.message.content = "short";
    const { theirs, ids } = expectParity(branch, { keepRecentTokens: 5_200 }, reply);
    expect(theirs.firstKeptEntryId).toBe(omitted.id);
    expect(ids).toEqual([first.id]);
  });

  test("returns null for an empty span", () => {
    const branch = new Branch();
    branch.user("short");
    branch.assistant("short");

    const prepared = prepareSource({
      branchEntries: branch.entries,
      contextWindow: 200_000,
      thresholdRatio: 0.7,
      settings: { keepRecentTokens: 2_000, reserveTokens: 16_384 },
    });
    const reference = prepareCompaction(branch.entries, {
      ...DEFAULT_COMPACTION_SETTINGS,
      keepRecentTokens: computeEffectiveKeepRecentTokens(2_000, 200_000, 0.7),
    });

    expect(prepared).toBeNull();
    expect(reference).toBeUndefined();
  });

  test("scales keepRecent above the raw setting at a 600K window", () => {
    const branch = new Branch();
    for (let i = 0; i < 17; i++) {
      branch.user(`u-${i}-${"u".repeat(4_000)}`);
      branch.assistant(`a-${i}-${"a".repeat(4_000)}`);
    }

    const { keepRecentEff } = expectParity(branch, {
      contextWindow: 600_000,
      thresholdRatio: 0.7,
      keepRecentTokens: 20_000,
    });
    expect(keepRecentEff).toBe(30_000);
    expect(keepRecentEff).toBeGreaterThan(20_000);
  });

  test("recovers previousManifest from sealed compaction details and rejects tampered seals", async () => {
    const { sealVerbatimManifest, extractVerbatimManifest } = await import("../src/verbatim-manifest");
    const branch = new Branch();
    branch.user("u".repeat(2_000));
    branch.assistant("a".repeat(2_000));
    const retained = branch.user("u".repeat(2_000));
    branch.assistant("a".repeat(2_000));

    const priorMsg = [{ role: "user", content: "보존 경로 C:\\prior\\keep.ts 유지." }];
    const extracted = extractVerbatimManifest(priorMsg);
    const sealed = sealVerbatimManifest(extracted, {
      sessionId: "sess-prep",
      spanIndex: 0,
      notesText: "Prior notes.",
    });

    const validBranch = new Branch();
    for (const e of branch.entries) validBranch.entries.push(e);
    validBranch.entries.push({
      id: "c-valid",
      parentId: validBranch.entries.at(-1)!.id,
      timestamp: TIMESTAMP,
      type: "compaction",
      summary: "Prior notes.",
      firstKeptEntryId: retained.id,
      tokensBefore: 1,
      details: { verbatimManifest: extracted, verbatimManifestSealed: sealed },
    } as unknown as SessionEntry);
    validBranch.user("u".repeat(2_000));
    validBranch.assistant("a".repeat(2_000));

    const validPrepared = prepareSource({
      branchEntries: validBranch.entries,
      contextWindow: 200_000,
      thresholdRatio: 0.7,
      settings: { keepRecentTokens: 2_000, reserveTokens: 16_384 },
    });
    expect(validPrepared?.previousManifest?.windowsPaths).toContain("C:\\prior\\keep.ts");
    expect(validPrepared?.previousManifestRejected).toBeUndefined();

    const tamperedBranch = new Branch();
    for (const e of branch.entries) tamperedBranch.entries.push(e);
    tamperedBranch.entries.push({
      id: "c-tamper",
      parentId: tamperedBranch.entries.at(-1)!.id,
      timestamp: TIMESTAMP,
      type: "compaction",
      summary: "Prior notes without path.",
      firstKeptEntryId: retained.id,
      tokensBefore: 1,
      details: {
        verbatimManifest: extracted,
        verbatimManifestSealed: { ...sealed, manifestDigest: "0".repeat(64) },
      },
    } as unknown as SessionEntry);
    tamperedBranch.user("u".repeat(2_000));
    tamperedBranch.assistant("a".repeat(2_000));

    const tamperedPrepared = prepareSource({
      branchEntries: tamperedBranch.entries,
      contextWindow: 200_000,
      thresholdRatio: 0.7,
      settings: { keepRecentTokens: 2_000, reserveTokens: 16_384 },
    });
    expect(tamperedPrepared?.previousManifestRejected).toBe(true);
    expect(tamperedPrepared?.previousManifest?.windowsPaths ?? []).not.toContain("C:\\prior\\keep.ts");
  });
});

describe("conservative estimate fallback", () => {
  test("counts ASCII, non-ASCII, and tool structure conservatively without dropping below builtin estimate", () => {
    const toolCallMsg = {
      role: "assistant",
      content: [
        { type: "text", text: "가".repeat(300) },
        { type: "toolCall", id: "c1", name: "read", arguments: { path: "src/app.ts", limit: 200 } },
      ],
      stopReason: "toolUse",
      timestamp: 0,
    };
    const tokens = estimateConservativeMessageTokens(toolCallMsg);
    // 300 CJK chars * 2 = 600 weighted + tool name/args (~40) => ceil(~640/3) + 16 + 12 >= 240
    expect(tokens).toBeGreaterThanOrEqual(240);

    const smallMsg = { role: "user", content: [{ type: "text", text: "hello" }], timestamp: 0 };
    expect(estimateConservativeMessageTokens(smallMsg)).toBeLessThan(30);
  });

  test("estimates outbound provider payloads and compacted branches accurately", () => {
    const payloadTokens = estimateConservativePayloadTokens({
      systemPrompt: "s".repeat(300),
      messages: [
        { role: "user", content: [{ type: "text", text: "u".repeat(3_000) }], timestamp: 0 },
        { role: "toolResult", content: [{ type: "text", text: "r".repeat(6_000) }], timestamp: 0 },
      ],
      tools: [{ name: "read", description: "read file" }],
    });
    expect(payloadTokens).toBeGreaterThan(3_000);

    const branch = new Branch();
    branch.user("u".repeat(12_000));
    const kept = branch.user("kept".repeat(50));
    branch.compaction("Prior compact summary.", kept.id);
    branch.assistant("a".repeat(300));
    // Old u(12_000) before compaction must not be double-counted after compaction.
    const branchTokens = estimateConservativeBranchTokens(branch.entries);
    expect(branchTokens).toBeLessThan(1_000);
  });
});
