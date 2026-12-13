import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

export const QUALIFIED_FILES = [
  "prompts.js", "task-intent.js", "policy.js", "idle.js", "speculative.js",
] as const;
export const QUALIFIED_FILES_PATH = ["dist", "core", "extensions", "builtin", "compaction"] as const;
export type QualifiedFile = (typeof QUALIFIED_FILES)[number];

// The interactive runner and session worker each contain a copy of the builtin.
// The entry point pins the runner chunk's name; hash the referenced bytes too.
export const BUNDLE_FILES = [
  "index.js", "runnerChunk", "runtime-manifest.json", "session-worker.js", "chunks/session-worker.js",
] as const;
export type Fingerprints = Partial<Record<QualifiedFile | (typeof BUNDLE_FILES)[number], string>>;

export function qualifiedFilesDirectory(packageDir: string): string {
  return join(packageDir, ...QUALIFIED_FILES_PATH);
}

export function fingerprintKeys(hashes: object) {
  return Object.hasOwn(hashes, "index.js") ? BUNDLE_FILES : QUALIFIED_FILES;
}

function sha256(bytes: Buffer): string {
  return createHash("sha256").update(bytes).digest("hex");
}

export function packageFingerprints(packageDir: string): Fingerprints {
  const bundle = join(packageDir, "dist", "bundle");
  const hashes: Fingerprints = {};
  if (existsSync(bundle)) {
    const index = readFileSync(join(bundle, "index.js"));
    const runner = /import\s*\{[^}]*\bExtensionRunner\b[^}]*\}\s*from\s*["']\.\/(chunks\/chunk-[\w-]+\.js)["']/
      .exec(index.toString("utf8"))?.[1];
    if (!runner) throw new Error("Cannot identify the senpi ExtensionRunner chunk");
    hashes["index.js"] = sha256(index);
    for (const key of BUNDLE_FILES) {
      if (key !== "index.js") {
        hashes[key] = sha256(readFileSync(join(bundle, key === "runnerChunk" ? runner : key)));
      }
    }
  } else {
    for (const key of QUALIFIED_FILES) {
      hashes[key] = sha256(readFileSync(join(qualifiedFilesDirectory(packageDir), key)));
    }
  }
  return hashes;
}
