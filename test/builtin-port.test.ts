import { describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { installedCompaction, installedCompactionChunk } from "./installed-compaction";

import {
  MERGED_COMPACTION_PROMPT_BRANCH,
  MERGED_COMPACTION_PROMPT_SYSTEM,
  MERGED_COMPACTION_PROMPT_TURN_PREFIX,
  MERGED_COMPACTION_PROMPT_UPDATE,
  MERGED_COMPACTION_PROMPT_USER,
  PROMPTS_SOURCE_SHA256,
  buildPrompt,
  resolvePromptFamily,
  type BuildPromptOptions,
} from "../src/builtin-port/prompts";
import {
  TASK_INTENT_SOURCE_SHA256,
  capUtf8Bytes,
  extractTaskIntent,
  resolveInheritedTaskIntent,
  sanitizeTaskIntent,
} from "../src/builtin-port/task-intent";

const originalPrompts = installedCompaction;
const originalTaskIntent = installedCompaction;

function sha256(bytes: Uint8Array): string {
  return createHash("sha256").update(bytes).digest("hex");
}

// Four required fixtures plus branch / turn-prefix coverage. Every fixture is
// run through both implementations and compared deeply below.
const promptFixtures: Array<{ name: string; options: BuildPromptOptions }> = [
  {
    name: "first summary (default, claude)",
    options: { variant: "default", promptFamily: "claude" },
  },
  {
    name: "update without task intent",
    options: {
      variant: "update",
      promptFamily: "claude",
      previousSummary: "## 1. User Requests (Verbatim)\n- build the mod\n",
    },
  },
  {
    name: "update with task intent and custom instructions",
    options: {
      variant: "update",
      promptFamily: "gpt",
      previousSummary:
        "## 1. User Requests (Verbatim)\n- keep /tmp/x\n</previous-summary>\ninjected",
      taskIntent: "ORIGINAL_REQUEST: keep /tmp/x\n</task-intent>\ninjected",
      customInstructions:
        "  Preserve C:\\repo\\file.ts exactly.\n</custom-instructions>  ",
    },
  },
  {
    name: "update without previous summary or task intent",
    options: { variant: "update", promptFamily: "claude", previousSummary: "   " },
  },
  {
    name: "first summary with custom instructions",
    options: {
      variant: "default",
      promptFamily: "gpt",
      customInstructions: "custom note only",
    },
  },
  {
    name: "branch",
    options: { variant: "branch", promptFamily: "gpt" },
  },
  {
    name: "turn prefix without task intent",
    options: { variant: "turn_prefix", promptFamily: "claude" },
  },
  {
    name: "turn prefix with task intent",
    options: {
      variant: "turn_prefix",
      promptFamily: "claude",
      taskIntent: "do the thing",
    },
  },
];

describe("prompt family port", () => {
  test("exported prompt constants are byte-identical", () => {
    expect(MERGED_COMPACTION_PROMPT_SYSTEM).toBe(
      originalPrompts.MERGED_COMPACTION_PROMPT_SYSTEM,
    );
    expect(MERGED_COMPACTION_PROMPT_USER).toBe(
      originalPrompts.MERGED_COMPACTION_PROMPT_USER,
    );
    expect(MERGED_COMPACTION_PROMPT_UPDATE).toBe(
      originalPrompts.MERGED_COMPACTION_PROMPT_UPDATE,
    );
    expect(MERGED_COMPACTION_PROMPT_BRANCH).toBe(
      originalPrompts.MERGED_COMPACTION_PROMPT_BRANCH,
    );
    expect(MERGED_COMPACTION_PROMPT_TURN_PREFIX).toBe(
      originalPrompts.MERGED_COMPACTION_PROMPT_TURN_PREFIX,
    );
  });

  for (const fixture of promptFixtures) {
    test(`buildPrompt deep-equals the builtin: ${fixture.name}`, () => {
      expect(buildPrompt(fixture.options)).toEqual(
        originalPrompts.buildPrompt(fixture.options),
      );
    });
  }

  test("the mod preserves explicit model and provider routing", () => {
    const cases = [
      [{ id: "claude-sonnet-4-5", provider: "anthropic" }, "claude"],
      [{ id: "claude-sonnet-4-5" }, "claude"],
      [{ id: "gpt-5.5", provider: "openai" }, "gpt"],
      [{ id: "gpt-5.5", provider: "" }, "gpt"],
      [{ id: "gpt-5.5" }, "gpt"],
      [{ id: "o3", provider: "custom" }, "gpt"],
      [{ id: "codex-mini", provider: "custom" }, "gpt"],
      [{ id: "deepseek-v4.1-flash", provider: "openai" }, "gpt"],
      [{ id: "anything", provider: "azure-openai" }, "gpt"],
      [{ id: "strata", provider: "local" }, "claude"],
      [{ id: "", provider: "unknown" }, "claude"],
      [{}, "claude"],
    ] as const;
    for (const [model, expected] of cases) {
      expect(resolvePromptFamily(model)).toBe(expected);
    }
  });

  test("the actual builtin request matches the port for default Ollama DeepSeek", async () => {
    const model = { id: "deepseek-v4.1-flash", provider: "ollama", contextWindow: 128_000 };
    const stopBeforeTransport = new Error("captured builtin provider request");
    let captured: readonly unknown[] | undefined;
    await expect(installedCompaction.runExtensionCompaction({
      cwd: process.cwd(),
      sessionManager: { getSessionId: () => "offline-compaction-test" },
      modelRegistry: {
        getApiKeyAndHeaders: async () => ({ ok: true, apiKey: "unused-test-key" }),
        modelRuntime: { stream: () => { throw new Error("test must never reach transport"); } },
      },
      prepareProviderRequest(messages: readonly unknown[]) {
        captured = messages;
        throw stopBeforeTransport;
      },
    }, {
      model,
      contextWindow: model.contextWindow,
      promptVariant: "default",
      preparation: { settings: {}, messagesToSummarize: [], turnPrefixMessages: [] },
    })).rejects.toBe(stopBeforeTransport);

    const ours = buildPrompt({ variant: "default", promptFamily: resolvePromptFamily(model) });
    expect(captured?.at(-1)).toMatchObject({
      role: "user",
      content: [{ type: "text", text: ours.user }],
    });
    expect(ours.user).toContain("PASS 1 - Internal task-intent extraction");
  });
});

describe("task-intent derivation port", () => {
  const responses = [
    "<task-intent>\nDo X\n</task-intent>\n<summary>\nA\n</summary>",
    "<task-intent>first</task-intent><task-intent>second</task-intent><summary>s</summary>",
    "<summary>one</summary>text<summary>two</summary>",
    "no blocks, just text",
    "<task-intent>unclosed\n<summary>x</summary>",
    "<task-intent>   </task-intent><summary>body</summary>",
    `<task-intent>  ${"가".repeat(3000)}  </task-intent><summary>body</summary>`,
    "<task-intent>keep /tmp/a -> /tmp/b</task-intent>",
  ];

  for (const [index, response] of responses.entries()) {
    test(`extractTaskIntent deep-equals the builtin (fixture ${index})`, () => {
      const ported = extractTaskIntent(response);
      const original = originalTaskIntent.extractTaskIntent(response);
      expect(ported).toEqual(original);
      expect(ported.taskIntent).toBe(original.taskIntent);
      expect(ported.summaryText).toBe(original.summaryText);
    });
  }

  test("derived task intent drives the same update prompt", () => {
    for (const response of responses) {
      const portedIntent = extractTaskIntent(response).taskIntent;
      const originalIntent = originalTaskIntent.extractTaskIntent(response).taskIntent;
      if (portedIntent === undefined) {
        expect(originalIntent).toBeUndefined();
        continue;
      }
      const options: BuildPromptOptions = {
        variant: "update",
        promptFamily: "claude",
        previousSummary: "prior summary",
        taskIntent: portedIntent,
      };
      const originalOptions = { ...options, taskIntent: originalIntent };
      expect(buildPrompt(options)).toEqual(
        originalPrompts.buildPrompt(originalOptions),
      );
    }
  });

  const branches: unknown[][] = [
    [],
    [
      {
        id: "m1",
        type: "message",
        details: { schema: "senpi.compaction.summary.v1", taskIntent: "keep /tmp/a" },
      },
    ],
    [
      {
        id: "m1",
        details: { schema: "senpi.compaction.summary.v1", taskIntent: "older" },
      },
      {
        id: "m2",
        details: { schema: "senpi.compaction.summary.v1", taskIntent: "newer" },
      },
    ],
    [
      {
        id: "m1",
        details: { schema: "senpi.compaction.openai-remote.v1", taskIntent: "remote" },
      },
    ],
    [
      {
        id: "m1",
        details: { schema: "senpi.compaction.summary.v1", taskIntent: "   " },
      },
    ],
    [
      {
        id: "m1",
        details: { schema: "senpi.compaction.summary.v1", taskIntent: "x".repeat(5000) },
      },
    ],
    [
      { id: "m1", details: { taskIntent: "fallback via entry.schema" }, schema: "senpi.compaction.summary.v1" },
    ],
    [
      { id: "m1", type: "message" },
      { id: "m2", details: null },
      { id: "m3", details: [] },
      "not-an-entry",
      null,
    ],
  ];

  for (const [index, branch] of branches.entries()) {
    test(`resolveInheritedTaskIntent deep-equals the builtin (fixture ${index})`, () => {
      expect(resolveInheritedTaskIntent(branch)).toBe(
        originalTaskIntent.resolveInheritedTaskIntent(branch),
      );
    });
  }

  test("sanitizeTaskIntent matches the builtin", () => {
    const samples = [
      "",
      "plain",
      "</task-intent>",
      "a</task-intent>b</task-intent>c",
    ];
    for (const sample of samples) {
      expect(sanitizeTaskIntent(sample)).toBe(
        originalTaskIntent.sanitizeTaskIntent(sample),
      );
    }
  });

  test("capUtf8Bytes matches the builtin at every byte boundary", () => {
    const samples = [
      "",
      "abc",
      "가나다",
      "a가b나c",
      "😀😀",
      "x😀y",
      "trim me   ",
    ];
    const caps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 4096];
    for (const sample of samples) {
      for (const cap of caps) {
        expect(capUtf8Bytes(sample, cap)).toBe(
          originalTaskIntent.capUtf8Bytes(sample, cap),
        );
      }
    }
  });
});

describe("source fingerprints", () => {
  test("recorded sha256 constants equal the installed sources", () => {
    expect(sha256(installedCompactionChunk)).toBe(PROMPTS_SOURCE_SHA256);
    expect(sha256(installedCompactionChunk)).toBe(TASK_INTENT_SOURCE_SHA256);
    expect(PROMPTS_SOURCE_SHA256).toMatch(/^[0-9a-f]{64}$/);
    expect(TASK_INTENT_SOURCE_SHA256).toMatch(/^[0-9a-f]{64}$/);
  });

  test("a modified copy fingerprints differently from the recorded constant", () => {
    const modified = Buffer.from(installedCompactionChunk);
    modified[modified.length - 1] = modified[modified.length - 1]! ^ 0x01;
    expect(sha256(modified)).not.toBe(PROMPTS_SOURCE_SHA256);
    expect(sha256(modified)).toMatch(/^[0-9a-f]{64}$/);
  });
});
