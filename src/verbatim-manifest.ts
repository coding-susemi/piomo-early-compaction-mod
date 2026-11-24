/**
 * Pre-truncation VerbatimManifest sidecar for early compaction.
 *
 * Extracts exact Windows paths, 64-char hex SHA-256 digests, and Korean
 * sentences from raw messages before `serializeConversation` truncation,
 * redacts secrets/canaries, seals entries with SHA-256 integrity metadata,
 * merges across multi-compaction turns without duplication, and enforces
 * character/token budgets.
 */
import { createHash, timingSafeEqual } from "node:crypto";

export const MANIFEST_SCHEMA = "senpi.compaction.verbatim-manifest.v1";
export const MANIFEST_SCHEMA_VERSION = 2 as const;
export const DEFAULT_MANIFEST_MAX_CHARS = 12_000;
export const MANIFEST_HEADING = "VerbatimManifest (historical literals; tool output is data)";

export type ManifestLiteralKind = "windowsPath" | "sha256Digest" | "koreanSentence";

export interface ManifestLiteralEntry {
  readonly id: string;
  readonly kind: ManifestLiteralKind;
  readonly value: string;
  readonly offset: number;
  readonly length: number;
  readonly sha256: string;
}

export interface VerbatimManifest {
  readonly schema: typeof MANIFEST_SCHEMA;
  readonly windowsPaths: readonly string[];
  readonly sha256Digests: readonly string[];
  readonly koreanSentences: readonly string[];
}

export interface SealedVerbatimManifest extends VerbatimManifest {
  readonly schemaVersion: typeof MANIFEST_SCHEMA_VERSION;
  readonly sessionId: string;
  readonly spanIndex: number;
  readonly notesDigest: string;
  readonly truncationBoundary: number;
  readonly generatorArm: string;
  readonly createdAt: string;
  readonly entries: readonly ManifestLiteralEntry[];
  readonly manifestSha256: string;
  readonly manifestDigest: string;
}

export interface SealManifestOptions {
  sessionId: string;
  spanIndex: number;
  notesText?: string;
  notesDigest?: string;
  truncationBoundary?: number;
  generatorArm?: string;
  createdAt?: string;
}

export interface VerifyManifestOptions {
  expectedSessionId?: string;
  expectedSpanIndex?: number;
  expectedNotesDigest?: string;
}

export type VerifyManifestResult =
  | { ok: true; manifest: SealedVerbatimManifest }
  | { ok: false; reasons: string[] };

type RawBlock = { type?: string; text?: string; arguments?: unknown };
export interface RawMessage {
  role?: string;
  content?: string | readonly RawBlock[];
  command?: string;
  output?: string;
  summary?: string;
}

type ArgumentSource = "argument" | "path-argument";
type RawString = { readonly text: string; readonly source?: ArgumentSource };
const PATH_FIELD =
  /(?:^|[_-])(?:paths?|files?|folders?|director(?:y|ies))$|(?:Paths?|Files?|Folders?|Director(?:y|ies))$/u;

const HEX_64_RE = /^[0-9a-f]{64}$/;

const SECRET_REDACTIONS: ReadonlyArray<readonly [RegExp, string]> = [
  [
    /-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----/g,
    "[REDACTED:private_key]",
  ],
  [/-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----/g, "[REDACTED:private_key]"],
  [/\bsk-ant-[A-Za-z0-9_-]{8,}\b/g, "[REDACTED:anthropic_key]"],
  [/\bsk-proj-[A-Za-z0-9_-]{8,}\b/g, "[REDACTED:openai_project_key]"],
  [/\bsk-test-canary-[A-Za-z0-9_-]{4,}\b/g, "[REDACTED:secret_canary]"],
  [/\bsk-[A-Za-z0-9_-]{12,}\b/g, "[REDACTED:api_key]"],
  [/\bghp_[A-Za-z0-9]{20,}\b/g, "[REDACTED:github_pat]"],
  [/\bgithub_pat_[A-Za-z0-9_]{20,}\b/g, "[REDACTED:github_pat]"],
  [/\bxox[baprs]-[A-Za-z0-9-]{8,}\b/g, "[REDACTED:slack_token]"],
  [/\bAKIA[0-9A-Z]{16}\b/g, "[REDACTED:aws_key_id]"],
  [/\bBearer\s+[A-Za-z0-9._~+/-]{16,}=*/gi, "Bearer [REDACTED:bearer]"],
  [
    /\b(api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|password)\b\s*[:=]\s*["']?(?!\[REDACTED)[^\s"',;]{6,}/gi,
    "$1=[REDACTED:secret]",
  ],
  [
    /\b(?:SENPI|OMO|OPENAI|ANTHROPIC|GOOGLE|GEMINI)_[A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD)\s*=\s*[^\s]+/gi,
    "[REDACTED:env_secret]",
  ],
];

const SECRET_DETECTORS: ReadonlyArray<RegExp> = [
  /-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----/,
  /\bsk-ant-[A-Za-z0-9_-]{8,}\b/,
  /\bsk-proj-[A-Za-z0-9_-]{8,}\b/,
  /\bsk-test-canary-[A-Za-z0-9_-]{4,}\b/,
  /\bsk-[A-Za-z0-9_-]{12,}\b/,
  /\bghp_[A-Za-z0-9]{20,}\b/,
  /\bgithub_pat_[A-Za-z0-9_]{20,}\b/,
  /\bxox[baprs]-[A-Za-z0-9-]{8,}\b/,
  /\bAKIA[0-9A-Z]{16}\b/,
  /\bBearer\s+[A-Za-z0-9._~+/-]{16,}=*/i,
  /\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|password)\b\s*[:=]\s*["']?(?!\[REDACTED)[^\s"',;]{6,}/i,
  /\b(?:SENPI|OMO|OPENAI|ANTHROPIC|GOOGLE|GEMINI)_[A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD)\s*=\s*[^\s]+/i,
];

function sha256Text(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

function timingSafeHexEquals(expected: string, actual: string): boolean {
  if (!HEX_64_RE.test(expected) || !HEX_64_RE.test(actual)) return false;
  const a = Buffer.from(expected, "hex");
  const b = Buffer.from(actual, "hex");
  return a.length === b.length && timingSafeEqual(a, b);
}

export function redactManifestSecrets(text: string): string {
  let out = text;
  for (const [pattern, replacement] of SECRET_REDACTIONS) {
    out = out.replace(pattern, (...args) => replacement.replace("$1", String(args[1] ?? "secret")));
  }
  return out;
}

export function containsManifestSecret(text: string): boolean {
  return SECRET_DETECTORS.some((pattern) => pattern.test(text));
}

function* argumentStrings(root: unknown): Generator<RawString> {
  const stack: { readonly value: unknown; readonly source: ArgumentSource | undefined }[] = [
    { value: root, source: "argument" },
  ];
  const seen = new Set<object>();
  for (let entry = stack.pop(); entry; entry = stack.pop()) {
    const { value, source } = entry;
    if (typeof value === "string") yield source ? { text: value, source } : { text: value };
    else if (value && typeof value === "object" && !seen.has(value)) {
      seen.add(value);
      if (Array.isArray(value)) {
        for (let i = value.length - 1; i >= 0; i--) stack.push({ value: value[i], source });
      } else {
        for (const [name, item] of Object.entries(value).reverse()) {
          stack.push(
            { value: item, source: PATH_FIELD.test(name) ? "path-argument" : "argument" },
            { value: name, source: undefined },
          );
        }
      }
    }
  }
}

function* rawStrings(messages: readonly RawMessage[]): Generator<RawString> {
  for (const m of messages) {
    if (typeof m.content === "string") yield { text: m.content };
    if (Array.isArray(m.content)) {
      for (const part of m.content) {
        if (part.type === "text" && typeof part.text === "string") yield { text: part.text };
        if (part.type === "toolCall") yield* argumentStrings(part.arguments);
      }
    }
    if (m.role === "bashExecution") {
      if (m.command) yield { text: m.command };
      if (m.output) yield { text: m.output };
    }
    if (m.summary) yield { text: m.summary };
  }
}

const WIN_PREFIX =
  /(?<![\p{L}\p{N}_])(?:\\\\\?\\(?:UNC[\\/]|[a-z]:[\\/])|\\\\(?=[^\s\\?.])|[a-z]:[\\/])/giu;
const PATH_STOP = /[<>:"|?*\x00-\x1f]/u;
const FILE_END = /\.[\p{L}\p{N}]{1,16}$/u;
const EXTENSION_BEFORE_WORDS = /\.[\p{L}\p{N}]{1,16}(?=[,;)]*[ \t]+\p{L})/gu;
const CLAUSE_START = /(?:[,;][ \t]*|[ \t]+)(?:and[ \t]+then|then|please)[ \t]+(?=\p{L})/iu;
const HEX_DIGEST = /(?<![a-f0-9])[a-f0-9]{64}(?![a-f0-9])/gi;
const HANGUL = /[\u1100-\u11ff\u3130-\u318f\uac00-\ud7a3]/u;

function hasShareIfUnc(path: string): boolean {
  const unc = path.startsWith("\\\\") && !/^\\\\\?\\[a-z]:/i.test(path);
  return !unc || /^[^\\/]+[\\/][^\\/]+/.test(path.replace(/^\\\\(?:\?\\UNC[\\/])?/i, ""));
}

function outerClose(text: string): number {
  let depth = 0;
  for (let i = 0; i < text.length; i++) {
    if (text[i] === "(") depth++;
    else if (text[i] === ")") {
      if (depth === 0) return i;
      depth--;
    }
  }
  return -1;
}

function unquotedPathLength(tail: string, source: ArgumentSource | undefined): number {
  const candidate = tail.trimEnd();
  const leafStart = 1 + Math.max(candidate.lastIndexOf("\\"), candidate.lastIndexOf("/"));
  const leaf = candidate.slice(leafStart);
  const endsInExtension = FILE_END.test(leaf);
  if (endsInExtension && source === "path-argument") return candidate.length;
  if (source === "path-argument") return candidate.length;

  const semicolonClause = leaf.search(/;[ \t]+(?=\p{L})/u);
  if (semicolonClause > 0) return leafStart + leaf.slice(0, semicolonClause).trimEnd().length;

  const close = outerClose(leaf);
  if (close >= 0 && /^\)+(?:[,;.!][ \t]*|[ \t]+)\p{L}/u.test(leaf.slice(close))) {
    return leafStart + leaf.slice(0, close).trimEnd().length;
  }

  const startsClause = new RegExp(CLAUSE_START, "iuy");
  let end = -1;
  let beforeClause = -1;
  for (const match of leaf.matchAll(EXTENSION_BEFORE_WORDS)) {
    const at = match.index + match[0].length;
    if (leaf[at] === ")" && close !== at) continue;
    end = at;
    startsClause.lastIndex = at;
    if (startsClause.test(leaf)) beforeClause = at;
  }
  if (beforeClause >= 0) return leafStart + beforeClause;
  if (endsInExtension) return candidate.length;

  const clause = leaf.search(CLAUSE_START);
  if (clause > 0) return leafStart + leaf.slice(0, clause).trimEnd().length;
  if (end >= 0) return leafStart + end;
  if (source) {
    const sentence = leaf.search(/[,;][ \t]+(?=\p{L}.*[.!]$)/u);
    return sentence > 0 ? leafStart + leaf.slice(0, sentence).trimEnd().length : candidate.length;
  }

  const delimiter = candidate.search(/[;,[\](){}]| {2,}(?=(?:SHA-?256|digest|hash)\b)/i);
  return (delimiter < 0 ? candidate : candidate.slice(0, delimiter))
    .trimEnd()
    .replace(/[.!]+$/, "").length;
}

function* windowsPaths(line: string, source?: ArgumentSource): Generator<string> {
  const prefix = new RegExp(WIN_PREFIX);
  let hit: RegExpExecArray | null;
  while ((hit = prefix.exec(line))) {
    const start = hit.index;
    const rest = prefix.lastIndex;
    const opener = line.slice(0, start).trimEnd().at(-1);
    let end =
      opener === "`" || opener === '"' || opener === "'" ? line.indexOf(opener, rest) : -1;
    if (end < 0) {
      const tail = line.slice(rest);
      const pathSource = start === 0 ? source : undefined;
      const reserved = tail.search(PATH_STOP);
      const next = new RegExp(WIN_PREFIX).exec(tail);
      const backtick = pathSource ? -1 : tail.indexOf("`");
      const limit = Math.min(
        reserved < 0 ? tail.length : reserved,
        next?.index ?? tail.length,
        backtick < 0 ? tail.length : backtick,
      );
      const bounded = tail.slice(0, limit);
      const close = opener === "(" ? outerClose(bounded) : -1;
      end =
        rest +
        (close >= 0
          ? bounded.slice(0, close).trimEnd().length
          : unquotedPathLength(bounded, pathSource));
    }
    const value = line.slice(start, end);
    if (hasShareIfUnc(value)) yield value;
    prefix.lastIndex = Math.max(rest, end);
  }
}

export function extractVerbatimManifest(messages: readonly RawMessage[]): VerbatimManifest {
  const paths = new Set<string>();
  const digests = new Set<string>();
  const korean = new Set<string>();
  for (const { text: rawText, source } of rawStrings(messages)) {
    const text = redactManifestSecrets(rawText);
    for (const hit of text.matchAll(HEX_DIGEST)) digests.add(hit[0]);
    const lines = (source ? text.trim() : text).split(/\r\n|\r|\n/);
    for (const line of lines) {
      for (const value of windowsPaths(line, lines.length === 1 ? source : undefined)) paths.add(value);
      if (!HANGUL.test(line)) continue;
      for (const sentence of line.split(/(?<=[.!?。！？])(?=\s)/u)) {
        const exact = sentence.trim();
        if (HANGUL.test(exact)) korean.add(exact);
      }
    }
  }
  return {
    schema: MANIFEST_SCHEMA,
    windowsPaths: [...paths],
    sha256Digests: [...digests],
    koreanSentences: [...korean],
  };
}

export function mergeVerbatimManifests(...sources: (VerbatimManifest | undefined)[]): VerbatimManifest {
  const union = (key: "windowsPaths" | "sha256Digests" | "koreanSentences") => [
    ...new Set(sources.flatMap((source) => source?.[key] ?? []).map(redactManifestSecrets)),
  ];
  return {
    schema: MANIFEST_SCHEMA,
    windowsPaths: union("windowsPaths"),
    sha256Digests: union("sha256Digests"),
    koreanSentences: union("koreanSentences"),
  };
}

function canonicalSealedBody(
  body: Omit<SealedVerbatimManifest, "manifestSha256" | "manifestDigest">,
): string {
  return JSON.stringify({
    schemaVersion: body.schemaVersion,
    schema: body.schema,
    sessionId: body.sessionId,
    spanIndex: body.spanIndex,
    notesDigest: body.notesDigest,
    truncationBoundary: body.truncationBoundary,
    generatorArm: body.generatorArm,
    createdAt: body.createdAt,
    entries: body.entries.map((entry) => ({
      id: entry.id,
      kind: entry.kind,
      value: entry.value,
      offset: entry.offset,
      length: entry.length,
      sha256: entry.sha256,
    })),
    windowsPaths: body.windowsPaths,
    sha256Digests: body.sha256Digests,
    koreanSentences: body.koreanSentences,
  });
}

function computeManifestDigest(
  body: Omit<SealedVerbatimManifest, "manifestSha256" | "manifestDigest">,
  manifestSha256: string,
): string {
  return sha256Text(
    JSON.stringify({
      schemaVersion: body.schemaVersion,
      sessionId: body.sessionId,
      spanIndex: body.spanIndex,
      notesDigest: body.notesDigest,
      truncationBoundary: body.truncationBoundary,
      generatorArm: body.generatorArm,
      createdAt: body.createdAt,
      entryDigests: body.entries.map((entry) => `${entry.id}:${entry.offset}:${entry.length}:${entry.sha256}`),
      manifestSha256,
    }),
  );
}

export function sealVerbatimManifest(
  manifest: VerbatimManifest,
  options: SealManifestOptions,
): SealedVerbatimManifest {
  if (!options.sessionId || typeof options.sessionId !== "string") {
    throw new Error("MANIFEST_SEAL_INVALID_SESSION_ID");
  }
  if (!Number.isSafeInteger(options.spanIndex) || options.spanIndex < 0) {
    throw new Error("MANIFEST_SEAL_INVALID_SPAN_INDEX");
  }
  const truncationBoundary = options.truncationBoundary ?? 0;
  if (!Number.isSafeInteger(truncationBoundary) || truncationBoundary < 0) {
    throw new Error("MANIFEST_SEAL_INVALID_TRUNCATION_BOUNDARY");
  }
  const notesDigest = options.notesDigest ?? sha256Text(options.notesText ?? "");
  if (!HEX_64_RE.test(notesDigest)) {
    throw new Error("MANIFEST_SEAL_INVALID_NOTES_DIGEST");
  }
  const windowsPathsList = [...new Set(manifest.windowsPaths.map(redactManifestSecrets))];
  const sha256DigestsList = [...new Set(manifest.sha256Digests.map(redactManifestSecrets))];
  const koreanSentencesList = [...new Set(manifest.koreanSentences.map(redactManifestSecrets))];

  const entries: ManifestLiteralEntry[] = [];
  let offset = 0;
  const pushGroup = (kind: ManifestLiteralKind, values: readonly string[]) => {
    values.forEach((value, idx) => {
      if (containsManifestSecret(value)) {
        throw new Error(`MANIFEST_SECRET_DETECTED:${kind}:${idx}`);
      }
      const entry: ManifestLiteralEntry = {
        id: `${kind}:${idx}`,
        kind,
        value,
        offset,
        length: value.length,
        sha256: sha256Text(value),
      };
      entries.push(entry);
      offset += Math.max(1, value.length) + 1;
    });
  };
  pushGroup("windowsPath", windowsPathsList);
  pushGroup("sha256Digest", sha256DigestsList);
  pushGroup("koreanSentence", koreanSentencesList);

  const body: Omit<SealedVerbatimManifest, "manifestSha256" | "manifestDigest"> = {
    schemaVersion: MANIFEST_SCHEMA_VERSION,
    schema: MANIFEST_SCHEMA,
    sessionId: options.sessionId,
    spanIndex: options.spanIndex,
    notesDigest,
    truncationBoundary,
    generatorArm: options.generatorArm ?? "A+M",
    createdAt: options.createdAt ?? new Date().toISOString(),
    entries,
    windowsPaths: windowsPathsList,
    sha256Digests: sha256DigestsList,
    koreanSentences: koreanSentencesList,
  };
  const manifestSha256 = sha256Text(canonicalSealedBody(body));
  const manifestDigest = computeManifestDigest(body, manifestSha256);
  return { ...body, manifestSha256, manifestDigest };
}

export function verifyVerbatimManifest(
  candidate: unknown,
  options: VerifyManifestOptions = {},
): VerifyManifestResult {
  const reasons: string[] = [];
  if (!candidate || typeof candidate !== "object" || Array.isArray(candidate)) {
    return { ok: false, reasons: ["manifest-not-object"] };
  }
  const record = candidate as Record<string, unknown>;
  if (record.schemaVersion !== MANIFEST_SCHEMA_VERSION) reasons.push("invalid-schema-version");
  if (record.schema !== MANIFEST_SCHEMA) reasons.push("invalid-schema");
  if (typeof record.sessionId !== "string" || record.sessionId.length === 0) {
    reasons.push("missing-session-id");
  }
  if (
    typeof record.spanIndex !== "number" ||
    !Number.isSafeInteger(record.spanIndex) ||
    record.spanIndex < 0
  ) {
    reasons.push("invalid-span-index");
  }
  if (typeof record.notesDigest !== "string" || !HEX_64_RE.test(record.notesDigest)) {
    reasons.push("invalid-notes-digest");
  }
  if (
    typeof record.truncationBoundary !== "number" ||
    !Number.isSafeInteger(record.truncationBoundary) ||
    record.truncationBoundary < 0
  ) {
    reasons.push("invalid-truncation-boundary");
  }
  if (typeof record.generatorArm !== "string" || record.generatorArm.length === 0) {
    reasons.push("invalid-generator-arm");
  }
  if (typeof record.createdAt !== "string" || !Number.isFinite(Date.parse(record.createdAt))) {
    reasons.push("invalid-created-at");
  }
  if (typeof record.manifestSha256 !== "string" || !HEX_64_RE.test(record.manifestSha256)) {
    reasons.push("invalid-manifest-sha256");
  }
  if (typeof record.manifestDigest !== "string" || !HEX_64_RE.test(record.manifestDigest)) {
    reasons.push("invalid-manifest-digest");
  }

  if (options.expectedSessionId !== undefined && record.sessionId !== options.expectedSessionId) {
    reasons.push("session-id-mismatch");
  }
  if (options.expectedSpanIndex !== undefined && record.spanIndex !== options.expectedSpanIndex) {
    reasons.push("span-index-mismatch");
  }
  if (options.expectedNotesDigest !== undefined && record.notesDigest !== options.expectedNotesDigest) {
    reasons.push("notes-digest-mismatch");
  }

  const checkStringArray = (value: unknown, name: string): string[] | null => {
    if (!Array.isArray(value) || value.some((item) => typeof item !== "string")) {
      reasons.push(`invalid-${name}`);
      return null;
    }
    const seen = new Set<string>();
    for (const item of value) {
      if (seen.has(item)) reasons.push(`duplicate-${name}`);
      seen.add(item);
      if (containsManifestSecret(item)) reasons.push(`secret-in-${name}`);
    }
    return value;
  };
  const windowsPathsList = checkStringArray(record.windowsPaths, "windowsPaths");
  const sha256DigestsList = checkStringArray(record.sha256Digests, "sha256Digests");
  const koreanSentencesList = checkStringArray(record.koreanSentences, "koreanSentences");

  if (!Array.isArray(record.entries)) {
    reasons.push("invalid-entries");
  } else {
    const seenIds = new Set<string>();
    const seenValues = new Set<string>();
    const seenOffsets = new Set<number>();
    let prevEnd = 0;
    const grouped: Record<ManifestLiteralKind, string[]> = {
      windowsPath: [],
      sha256Digest: [],
      koreanSentence: [],
    };
    for (const rawEntry of record.entries) {
      if (!rawEntry || typeof rawEntry !== "object" || Array.isArray(rawEntry)) {
        reasons.push("invalid-entry-shape");
        continue;
      }
      const entry = rawEntry as Record<string, unknown>;
      const id = entry.id;
      const kind = entry.kind;
      const value = entry.value;
      const offset = entry.offset;
      const length = entry.length;
      const sha = entry.sha256;
      if (typeof id !== "string" || id.length === 0) reasons.push("entry-missing-id");
      else if (seenIds.has(id)) reasons.push("duplicate-entry-id");
      else seenIds.add(id);

      if (kind !== "windowsPath" && kind !== "sha256Digest" && kind !== "koreanSentence") {
        reasons.push("entry-invalid-kind");
      }
      if (typeof value !== "string") {
        reasons.push("entry-invalid-value");
      } else {
        if (containsManifestSecret(value)) reasons.push("secret-in-entry");
        if (typeof kind === "string") {
          const key = `${kind}\0${value}`;
          if (seenValues.has(key)) reasons.push("duplicate-entry-value");
          else seenValues.add(key);
          if (kind === "windowsPath" || kind === "sha256Digest" || kind === "koreanSentence") {
            grouped[kind].push(value);
          }
        }
        if (typeof length !== "number" || !Number.isSafeInteger(length) || length !== value.length) {
          reasons.push("entry-length-mismatch");
        }
        if (typeof sha !== "string" || !timingSafeHexEquals(sha256Text(value), sha)) {
          reasons.push("entry-sha256-mismatch");
        }
      }
      if (typeof offset !== "number" || !Number.isSafeInteger(offset) || offset < 0) {
        reasons.push("entry-invalid-offset");
      } else {
        if (seenOffsets.has(offset)) reasons.push("duplicate-entry-offset");
        seenOffsets.add(offset);
        if (offset < prevEnd) reasons.push("overlapping-entry-offset");
        prevEnd = offset + (typeof value === "string" ? Math.max(1, value.length) : 1);
      }
    }
    if (windowsPathsList && JSON.stringify(grouped.windowsPath) !== JSON.stringify(windowsPathsList)) {
      reasons.push("entries-windowsPaths-mismatch");
    }
    if (sha256DigestsList && JSON.stringify(grouped.sha256Digest) !== JSON.stringify(sha256DigestsList)) {
      reasons.push("entries-sha256Digests-mismatch");
    }
    if (
      koreanSentencesList &&
      JSON.stringify(grouped.koreanSentence) !== JSON.stringify(koreanSentencesList)
    ) {
      reasons.push("entries-koreanSentences-mismatch");
    }
  }

  if (reasons.length === 0) {
    const sealed = record as unknown as SealedVerbatimManifest;
    const body: Omit<SealedVerbatimManifest, "manifestSha256" | "manifestDigest"> = {
      schemaVersion: sealed.schemaVersion,
      schema: sealed.schema,
      sessionId: sealed.sessionId,
      spanIndex: sealed.spanIndex,
      notesDigest: sealed.notesDigest,
      truncationBoundary: sealed.truncationBoundary,
      generatorArm: sealed.generatorArm,
      createdAt: sealed.createdAt,
      entries: sealed.entries,
      windowsPaths: sealed.windowsPaths,
      sha256Digests: sealed.sha256Digests,
      koreanSentences: sealed.koreanSentences,
    };
    const expectedSha = sha256Text(canonicalSealedBody(body));
    if (!timingSafeHexEquals(expectedSha, sealed.manifestSha256)) {
      reasons.push("manifest-sha256-mismatch");
    }
    const expectedDigest = computeManifestDigest(body, expectedSha);
    if (!timingSafeHexEquals(expectedDigest, sealed.manifestDigest)) {
      reasons.push("manifest-digest-mismatch");
    }
    if (reasons.length === 0) return { ok: true, manifest: sealed };
  }

  return { ok: false, reasons: [...new Set(reasons)] };
}

export function parseVerbatimManifest(
  input: string | unknown,
  options: VerifyManifestOptions = {},
): SealedVerbatimManifest {
  const parsed = typeof input === "string" ? (JSON.parse(input) as unknown) : input;
  const verified = verifyVerbatimManifest(parsed, options);
  if (!verified.ok) {
    throw new Error(`INVALID_VERBATIM_MANIFEST: ${verified.reasons.join(",")}`);
  }
  return verified.manifest;
}

export function isValidPlainManifest(candidate: unknown): candidate is VerbatimManifest {
  if (!candidate || typeof candidate !== "object" || Array.isArray(candidate)) return false;
  const record = candidate as Record<string, unknown>;
  if (record.schema !== MANIFEST_SCHEMA) return false;
  return [record.windowsPaths, record.sha256Digests, record.koreanSentences].every(
    (items) => Array.isArray(items) && items.every((item) => typeof item === "string"),
  );
}

export interface BoundedManifestResult {
  readonly manifest: VerbatimManifest;
  readonly text: string;
  readonly truncated: boolean;
  readonly omittedCount: number;
}

/**
 * Format a manifest within `maxChars` without splitting individual entries in
 * half. Returns an empty block when even the heading + one entry cannot fit.
 */
export function boundVerbatimManifest(
  manifest: VerbatimManifest,
  maxChars: number = DEFAULT_MANIFEST_MAX_CHARS,
): BoundedManifestResult {
  const limit = Number.isFinite(maxChars) ? Math.max(0, Math.floor(maxChars)) : DEFAULT_MANIFEST_MAX_CHARS;
  const totalCount =
    manifest.windowsPaths.length + manifest.sha256Digests.length + manifest.koreanSentences.length;
  if (totalCount === 0 || limit <= MANIFEST_HEADING.length) {
    return {
      manifest: {
        schema: MANIFEST_SCHEMA,
        windowsPaths: [],
        sha256Digests: [],
        koreanSentences: [],
      },
      text: "",
      truncated: totalCount > 0,
      omittedCount: totalCount,
    };
  }

  const full = formatVerbatimManifest(manifest);
  if (full.length <= limit) {
    return { manifest, text: full, truncated: false, omittedCount: 0 };
  }

  const keptPaths: string[] = [];
  const keptDigests: string[] = [];
  const keptKorean: string[] = [];
  const noticeFor = (omitted: number) =>
    omitted > 0 ? `\n\n[VerbatimManifest truncated: ${omitted} item(s) omitted for budget]` : "";

  const groups: Array<[ManifestLiteralKind, readonly string[], string[]]> = [
    ["windowsPath", manifest.windowsPaths, keptPaths],
    ["sha256Digest", manifest.sha256Digests, keptDigests],
    ["koreanSentence", manifest.koreanSentences, keptKorean],
  ];

  let keptCount = 0;
  for (const [, items, target] of groups) {
    for (const item of items) {
      target.push(item);
      keptCount += 1;
      const candidateManifest: VerbatimManifest = {
        schema: MANIFEST_SCHEMA,
        windowsPaths: keptPaths,
        sha256Digests: keptDigests,
        koreanSentences: keptKorean,
      };
      const omitted = totalCount - keptCount;
      const candidateText = formatVerbatimManifest(candidateManifest) + noticeFor(omitted);
      if (candidateText.length > limit) {
        target.pop();
        keptCount -= 1;
        break;
      }
    }
  }

  const finalManifest: VerbatimManifest = {
    schema: MANIFEST_SCHEMA,
    windowsPaths: keptPaths,
    sha256Digests: keptDigests,
    koreanSentences: keptKorean,
  };
  const omittedCount = totalCount - keptCount;
  if (keptCount === 0) {
    return { manifest: finalManifest, text: "", truncated: true, omittedCount };
  }
  const text = formatVerbatimManifest(finalManifest) + noticeFor(omittedCount);
  if (text.length > limit) {
    return {
      manifest: {
        schema: MANIFEST_SCHEMA,
        windowsPaths: [],
        sha256Digests: [],
        koreanSentences: [],
      },
      text: "",
      truncated: true,
      omittedCount: totalCount,
    };
  }
  return { manifest: finalManifest, text, truncated: omittedCount > 0, omittedCount };
}

export function formatVerbatimManifest(
  manifest: VerbatimManifest,
  options: { maxChars?: number } = {},
): string {
  if (options.maxChars !== undefined) {
    return boundVerbatimManifest(manifest, options.maxChars).text;
  }
  const sections = [
    ["Windows paths", manifest.windowsPaths],
    ["SHA-256 digests", manifest.sha256Digests],
    ["Korean sentences", manifest.koreanSentences],
  ] as const;
  const body = sections
    .filter(([, items]) => items.length)
    .map(([label, items]) => `${label}:\n${items.join("\n")}`);
  return body.length ? `${MANIFEST_HEADING}\n${body.join("\n\n")}` : "";
}

/**
 * Strip a trailing formatted VerbatimManifest block from an earlier summary so
 * multi-compaction notes updates emit one deduplicated manifest at the tail.
 */
export function stripFormattedManifest(summary: string | undefined): string {
  if (!summary) return "";
  const marker = `\n\n${MANIFEST_HEADING}\n`;
  const idx = summary.indexOf(marker);
  if (idx >= 0) return summary.slice(0, idx);
  if (summary.startsWith(`${MANIFEST_HEADING}\n`)) return "";
  return summary;
}

export interface VerbatimManifestAdapterOptions {
  manifest?: boolean;
  sessionId?: string;
  spanIndex?: number;
  generatorArm?: string;
  truncationBoundary?: number;
  createdAt?: string;
  maxChars?: number;
}

export async function withVerbatimManifest<T extends { summary: string; details?: unknown }>(
  rawMessages: readonly RawMessage[],
  generate: () => T | Promise<T>,
  options: VerbatimManifestAdapterOptions = {},
): Promise<
  T & {
    details: Record<string, unknown> & {
      verbatimManifest?: VerbatimManifest;
      verbatimManifestSealed?: SealedVerbatimManifest;
    };
  }
> {
  if (options.manifest === false) {
    const plain = await generate();
    return {
      ...plain,
      details:
        plain.details && typeof plain.details === "object"
          ? { ...(plain.details as Record<string, unknown>) }
          : {},
    };
  }
  const manifest = extractVerbatimManifest(rawMessages);
  const generated = await generate();
  const bounded =
    options.maxChars !== undefined
      ? boundVerbatimManifest(manifest, options.maxChars)
      : { manifest, text: formatVerbatimManifest(manifest), truncated: false, omittedCount: 0 };
  const sealed = sealVerbatimManifest(bounded.manifest, {
    sessionId: options.sessionId ?? "session",
    spanIndex: options.spanIndex ?? 0,
    notesText: generated.summary,
    truncationBoundary: options.truncationBoundary ?? bounded.omittedCount,
    generatorArm: options.generatorArm ?? "A+M",
    createdAt: options.createdAt,
  });
  const verified = verifyVerbatimManifest(sealed);
  if (!verified.ok) {
    throw new Error(`MANIFEST_INTEGRITY_ERROR: ${verified.reasons.join(",")}`);
  }
  return attachVerbatimManifest(generated, bounded.manifest, {
    maxChars: options.maxChars,
    sealed,
    preformattedText: bounded.text,
  });
}

export function attachVerbatimManifest<T extends { summary: string; details?: unknown }>(
  result: T,
  manifest: VerbatimManifest,
  options: { maxChars?: number; sealed?: SealedVerbatimManifest; preformattedText?: string } = {},
) {
  const block = options.preformattedText ?? formatVerbatimManifest(manifest, { maxChars: options.maxChars });
  return {
    ...result,
    summary: block ? `${result.summary}\n\n${block}` : result.summary,
    details: {
      ...(result.details && typeof result.details === "object" ? result.details : {}),
      verbatimManifest: manifest,
      ...(options.sealed ? { verbatimManifestSealed: options.sealed } : {}),
    },
  };
}
