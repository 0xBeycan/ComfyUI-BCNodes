// This pack's part of the UI tests, the one file of tests/ui that is the pack's own: the prefix of its extensions'
// names, which tells the fixture that the pack's web files are loaded, and the files its tests pick, written into the
// test ComfyUI's base directory before it starts (tests/ui/server.ts).
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

export const extensionPrefix = "BCNodes";

// Empty LoRA files under the names the Power Lora Loader test picks; ComfyUI lists them as it lists real ones.
export function prepare(base: string): Promise<void> {
	const loras = join(base, "models", "loras");
	mkdirSync(loras, { recursive: true });
	for (const name of ["subject_a.safetensors", "subject_b.safetensors"]) writeFileSync(join(loras, name), "");
	return Promise.resolve();
}
