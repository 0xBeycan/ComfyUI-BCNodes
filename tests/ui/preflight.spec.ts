// PreFlight Outcome's record list (docs/guide/preflight.md): it follows the feedback store without a reload. When PreFlight
// Report logs a prediction, every Outcome node lists it at once; a node added afterwards starts on the newest record;
// the prompt carries the record picked; a saved workflow's record is never rewritten on load, even when the list no
// longer holds it.
import { type Comfy, expect, type NodeId, test } from "./fixtures.ts";
import { isRecord, openWorkflow, outputOf, run, typeInto, workflow } from "./group_c.ts";

const record = (comfy: Comfy, id: NodeId) =>
	comfy.page.evaluate((id) => window.app?.graph.getNodeById(id)?.widgets?.find((w) => w.name === "record")?.value, id);

const inputIndex = async (comfy: Comfy, id: NodeId, name: string) => {
	const index = (await comfy.inputs(id)).findIndex((i) => i.name === name);
	if (index < 0) throw new Error(`node ${id} has no input ${name}`);
	return index;
};

// The record list as the server gives it.
async function serverRecords(comfy: Comfy): Promise<string[]> {
	const data: unknown = await (await comfy.page.request.get("/api/bcnodes/preflight/records")).json();
	if (!isRecord(data) || !Array.isArray(data.records)) throw new Error("the record route gave no list");
	return data.records.map(String);
}

test("PreFlight Outcome lists a prediction as soon as Report logs it", async ({ comfy }) => {
	const outcome = await comfy.addNode("BC_PreFlightOutcome", [900, 500]);
	const text = await comfy.addNode("PrimitiveString", [60, 120]);
	const report = await comfy.addNode("BC_PreFlightReport", [400, 120]);
	const preview = await comfy.addNode("PreviewAny", [900, 120]);
	await comfy.connect(text, 0, report, await inputIndex(comfy, report, "observations_json"));
	await comfy.connect(report, 1, preview, 0);
	await typeInto(comfy, text, "value", "{}");

	const result = await run(comfy);
	expect(result.status).toBe("success");
	const summary = JSON.stringify(outputOf(result, preview).text);
	const id = /record: ([0-9a-f]+)/.exec(summary)?.[1];
	if (!id) throw new Error(`Report logged no record: ${summary}`);
	const newest = (await serverRecords(comfy))[0] ?? "";
	expect(newest.startsWith(`${id} `), "the server lists the prediction first").toBe(true);

	await test.step("the Outcome node already there lists it, and it can be picked", async () => {
		await comfy.pickCombo(outcome, "record", newest);
		expect(await record(comfy, outcome)).toBe(newest);
	});

	await test.step("an Outcome node added now starts on the newest record, and the prompt carries it", async () => {
		const added = await comfy.addNode("BC_PreFlightOutcome", [900, 800]);
		await expect.poll(() => record(comfy, added)).toBe(newest);
		expect((await comfy.apiPrompt())[added]?.inputs.record).toBe(newest);
	});

	await test.step("a saved workflow's record stays as saved, even one the list no longer holds", async () => {
		const gone = '00000000 · 01-01 00:00 · IG:OK TT:OK X:OK · ?/? · ""';
		const saved = await workflow(comfy);
		if (!isRecord(saved) || !Array.isArray(saved.nodes)) throw new Error("no saved workflow");
		for (const node of saved.nodes)
			if (isRecord(node) && String(node.id) === String(outcome) && Array.isArray(node.widgets_values)) {
				node.widgets_values[0] = gone;
				// frontend 1.61 restores a widget by its name when the file has named values (on by default)
				if (isRecord(node.widgets_values_named)) node.widgets_values_named.record = gone;
			}
		await openWorkflow(comfy, saved);
		// An absence: the record does not change, so there is no state to wait for; the window covers the list the
		// loaded node asks the server for.
		await comfy.page.waitForTimeout(800);
		expect(await record(comfy, outcome)).toBe(gone);
		expect((await comfy.apiPrompt())[outcome]?.inputs.record).toBe(gone);
	});
});
