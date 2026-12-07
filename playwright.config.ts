// The UI tests (tests/ui): Playwright's Chromium, headless, on the real frontend of a ComfyUI of the tests' own
// (tests/ui/server.ts), in both renderers: the project "classic" (the node canvas) and "vue" (Vue nodes).
// In ComfyUI-Docker's dev image or CI's ComfyUI image: pnpm test:ui
import { defineConfig } from "@playwright/test";
import type { Options } from "./tests/ui/fixtures.ts";

const port = process.env.UI_TEST_PORT ?? "8190";

export default defineConfig<Options>({
	testDir: "tests/ui",
	workers: 1,
	timeout: 120_000,
	reporter: "list",
	use: {
		baseURL: `http://127.0.0.1:${port}`,
		viewport: { width: 1600, height: 1000 },
	},
	webServer: {
		command: "node tests/ui/server.ts",
		url: `http://127.0.0.1:${port}/system_stats`,
		timeout: 240_000,
		reuseExistingServer: false,
		stdout: "ignore",
		stderr: "pipe",
	},
	projects: [
		{ name: "classic", use: { renderer: "classic" } },
		{ name: "vue", use: { renderer: "vue" } },
	],
});
