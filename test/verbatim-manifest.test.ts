import { describe, expect, test } from "bun:test";
import {
  boundVerbatimManifest,
  containsManifestSecret,
  extractVerbatimManifest,
  formatVerbatimManifest,
  MANIFEST_HEADING,
  MANIFEST_SCHEMA,
  MANIFEST_SCHEMA_VERSION,
  mergeVerbatimManifests,
  parseVerbatimManifest,
  sealVerbatimManifest,
  stripFormattedManifest,
  verifyVerbatimManifest,
} from "../src/verbatim-manifest";

describe("verbatim-manifest", () => {
  const digest = "fedcba9876543210".repeat(4);
  const longPath = String.raw`\\?\D:\very  long` + "\\" + "x".repeat(255) + ".json";
  const korean1 = "뷁 문구를 바꾸지 마세요.";
  const korean2 = "힣 경로는  공백까지 그대로 유지하세요.";

  test("extracts long Windows paths, SHA-256 digests, and Korean sentences from raw messages", () => {
    const messages = [
      {
        role: "user",
        content: `${korean1} ${korean2}\n경로: ${longPath}`,
      },
      {
        role: "assistant",
        content: [
          {
            type: "toolCall",
            arguments: {
              path: String.raw`C:\staging\double  space\target.json`,
              note: "x".repeat(2500) + ` ${digest} ` + "y".repeat(500),
            },
          },
        ],
      },
    ];
    const manifest = extractVerbatimManifest(messages);
    expect(manifest.schema).toBe(MANIFEST_SCHEMA);
    expect(manifest.windowsPaths).toContain(longPath);
    expect(manifest.windowsPaths).toContain(String.raw`C:\staging\double  space\target.json`);
    expect(manifest.sha256Digests).toEqual([digest]);
    expect(manifest.koreanSentences).toEqual(expect.arrayContaining([korean1, korean2]));
  });

  test("redacts secret canaries and API tokens before extraction and blocks unredacted secrets on verify", () => {
    const canary = "sk-test-canary-first-write-999";
    const anthropic = "sk-ant-api03-abcdefghijklmnopqrstuvwxyz123456";
    const ghp = "ghp_1234567890abcdefghijklmnopqrstuvwx";
    const manifest = extractVerbatimManifest([
      {
        role: "user",
        content: `비밀키 ${canary} 와 ${anthropic} 와 ${ghp} 는 제외하고 C:\\repo\\safe.ts 만 남기세요.`,
      },
    ]);
    const formatted = formatVerbatimManifest(manifest);
    expect(formatted).not.toContain(canary);
    expect(formatted).not.toContain(anthropic);
    expect(formatted).not.toContain(ghp);
    expect(containsManifestSecret(formatted)).toBe(false);
    expect(manifest.windowsPaths).toContain("C:\\repo\\safe.ts");

    const sealed = sealVerbatimManifest(manifest, {
      sessionId: "sess-1",
      spanIndex: 0,
      notesText: "safe notes",
    });
    const tamperedSecret = {
      ...sealed,
      koreanSentences: [`${canary} leaked`],
    };
    const res = verifyVerbatimManifest(tamperedSecret);
    expect(res.ok).toBe(false);
    if (!res.ok) {
      expect(res.reasons).toContain("secret-in-koreanSentences");
    }
  });

  test("seals and verifies integrity, rejecting tamper, missing entry, and duplicate offset/id", () => {
    const base = extractVerbatimManifest([
      { role: "user", content: `확인: C:\\a\\b.ts 및 ${digest} 유지하세요.` },
    ]);
    const sealed = sealVerbatimManifest(base, {
      sessionId: "sess-integrity",
      spanIndex: 1,
      notesText: "notes body",
      generatorArm: "A+M",
    });
    expect(sealed.schemaVersion).toBe(MANIFEST_SCHEMA_VERSION);
    expect(verifyVerbatimManifest(sealed, { expectedSessionId: "sess-integrity", expectedSpanIndex: 1 }).ok).toBe(true);
    expect(parseVerbatimManifest(JSON.stringify(sealed))).toEqual(sealed);

    expect(
      verifyVerbatimManifest({
        ...sealed,
        entries: sealed.entries.map((entry, idx) =>
          idx === 0 ? { ...entry, value: `${entry.value}z` } : entry,
        ),
      }).ok,
    ).toBe(false);

    expect(
      verifyVerbatimManifest({
        ...sealed,
        manifestDigest: "0".repeat(64),
      }).ok,
    ).toBe(false);

    expect(
      verifyVerbatimManifest({
        ...sealed,
        entries: sealed.entries.slice(1),
      }).ok,
    ).toBe(false);

    expect(
      verifyVerbatimManifest({
        ...sealed,
        entries: sealed.entries.map((entry, idx) =>
          idx === 1 ? { ...entry, offset: sealed.entries[0]!.offset } : entry,
        ),
      }).ok,
    ).toBe(false);
  });

  test("merges manifests across compactions without duplicating literals", () => {
    const m1 = extractVerbatimManifest([
      { role: "user", content: `C:\\repo\\one.ts 와 ${digest} 유지.` },
    ]);
    const m2 = extractVerbatimManifest([
      { role: "user", content: `C:\\repo\\one.ts 와 C:\\repo\\two.ts 유지.` },
    ]);
    const merged = mergeVerbatimManifests(m1, m2);
    expect(merged.windowsPaths).toEqual(["C:\\repo\\one.ts", "C:\\repo\\two.ts"]);
    expect(merged.sha256Digests).toEqual([digest]);
    expect(merged.koreanSentences).toEqual([
      `C:\\repo\\one.ts 와 ${digest} 유지.`,
      `C:\\repo\\one.ts 와 C:\\repo\\two.ts 유지.`,
    ]);
  });

  test("boundVerbatimManifest enforces maxChars cleanly without mid-entry cuts", () => {
    const paths = Array.from({ length: 20 }, (_, i) => `C:\\workspace\\dir-${i}\\file-${i}.ts`);
    const manifest = {
      schema: MANIFEST_SCHEMA as typeof MANIFEST_SCHEMA,
      windowsPaths: paths,
      sha256Digests: [digest],
      koreanSentences: [korean1],
    };
    const bounded = boundVerbatimManifest(manifest, 320);
    expect(bounded.truncated).toBe(true);
    expect(bounded.omittedCount).toBeGreaterThan(0);
    expect(bounded.text.length).toBeLessThanOrEqual(320);
    expect(bounded.text).toContain(MANIFEST_HEADING);
    expect(bounded.text).toContain("truncated:");
    for (const kept of bounded.manifest.windowsPaths) {
      expect(paths).toContain(kept);
    }

    const tiny = boundVerbatimManifest(manifest, 20);
    expect(tiny.truncated).toBe(true);
    expect(tiny.text).toBe("");
    expect(tiny.omittedCount).toBe(paths.length + 2);
  });

  test("stripFormattedManifest removes trailing VerbatimManifest block only", () => {
    const notes = "BASE NOTES\n\n---\nHeader\nBody";
    const m = extractVerbatimManifest([{ role: "user", content: "C:\\a\\b.ts 유지." }]);
    const combined = `${notes}\n\n${formatVerbatimManifest(m)}`;
    expect(stripFormattedManifest(combined)).toBe(notes);
    expect(stripFormattedManifest(notes)).toBe(notes);
  });
});
