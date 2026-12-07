// The UI tests' ComfyUI, started by Playwright's webServer (playwright.config.ts): its own port and its own user,
// input, output, temp and models folders in a temporary directory, this pack the only custom node pack. The models
// folder holds empty files under the names the tests pick, listed by ComfyUI as it lists real ones.
// COMFYUI_DIR (default /opt/ComfyUI), UI_TEST_PORT (default 8190).
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const LORAS = ["subject_a.safetensors", "subject_b.safetensors"];

const comfy = process.env.COMFYUI_DIR ?? "/opt/ComfyUI";
const port = process.env.UI_TEST_PORT ?? "8190";
const base = mkdtempSync(join(tmpdir(), "bcnodes-ui-"));
const dir = (name: string) => {
	const path = join(base, name);
	mkdirSync(path, { recursive: true });
	return path;
};
const loras = dir("models/loras");
for (const name of LORAS) writeFileSync(join(loras, name), "");
const modelPaths = join(base, "extra_model_paths.yaml");
writeFileSync(modelPaths, `bcnodes_ui_tests:\n  base_path: ${join(base, "models")}\n  loras: loras\n`);

const server = spawn(
	"python",
	[
		join(comfy, "main.py"),
		"--cpu",
		"--listen",
		"127.0.0.1",
		"--port",
		port,
		"--disable-auto-launch",
		"--disable-all-custom-nodes",
		"--whitelist-custom-nodes",
		"comfyui-bcnodes",
		"--user-directory",
		dir("user"),
		"--input-directory",
		dir("input"),
		"--output-directory",
		dir("output"),
		"--temp-directory",
		dir("temp"),
		"--extra-model-paths-config",
		modelPaths,
	],
	{ cwd: comfy, stdio: "inherit" },
);

function stop() {
	server.kill("SIGTERM");
}
process.on("SIGTERM", stop);
process.on("SIGINT", stop);
server.on("exit", (code) => {
	rmSync(base, { recursive: true, force: true });
	process.exit(code ?? 0);
});
