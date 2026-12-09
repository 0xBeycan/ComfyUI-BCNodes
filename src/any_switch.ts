import type { LGraphNode } from "@comfyorg/comfyui-frontend-types";
import { app } from "../../../scripts/app.js";
import { after } from "./edited_fields.js";
import { applyType, followedType } from "./wildcard_type.js";

// Any Switch — wildcard inputs that grow as they are connected. Keeps one
// empty slot after the last connected one, drops empty slots in the middle,
// numbers them any_01, any_02, ... and lets the socket type follow whatever
// is connected (wildcard_type.js).

const NODE_TYPE = "BC_AnySwitch";
const SLOT_RE = /^any_\d+$/;
const MIN_SLOTS = 2;

const slotName = (i: number) => `any_${String(i).padStart(2, "0")}`;

function listSlots(node: LGraphNode): number[] {
	const slots: number[] = [];
	for (let i = 0; i < node.inputs.length; i++) {
		if (SLOT_RE.test(String(node.inputs[i]?.name ?? ""))) slots.push(i);
	}
	return slots;
}

function stabilize(node: LGraphNode): void {
	let changed = false;
	const width = node.size[0];

	let slots = listSlots(node);
	for (let k = slots.length - 2; k >= 0 && slots.length > MIN_SLOTS; k--) {
		const slot = slots[k];
		if (slot !== undefined && !node.isInputConnected(slot)) {
			node.removeInput(slot);
			slots = listSlots(node);
			changed = true;
		}
	}
	while (listSlots(node).length < MIN_SLOTS) {
		node.addInput(slotName(listSlots(node).length + 1), "*");
		changed = true;
	}
	slots = listSlots(node);
	const last = slots[slots.length - 1];
	if (last !== undefined && node.isInputConnected(last)) {
		node.addInput(slotName(slots.length + 1), "*");
		changed = true;
	}

	slots = listSlots(node);
	slots.forEach((slot, k) => {
		const input = node.inputs[slot];
		const name = slotName(k + 1);
		if (input && input.name !== name) {
			input.name = name;
			input.label = undefined;
			input.localized_name = undefined;
			changed = true;
		}
	});
	if (applyType(node, slots, followedType(node, slots))) changed = true;

	if (changed) {
		const computed = node.computeSize();
		node.setSize([Math.max(width, computed[0]), Math.max(node.size[1], computed[1])]);
		node.setDirtyCanvas?.(true, true);
	}
}

// Each hook runs after the node's own (edited_fields.after).
type Configure = Parameters<NonNullable<LGraphNode["onConfigure"]>>;
type ConnectionsChange = Parameters<NonNullable<LGraphNode["onConnectionsChange"]>>;

app.registerExtension({
	name: "BCNodes.AnySwitch",

	beforeRegisterNodeDef(nodeType, nodeData) {
		if (nodeData.name !== NODE_TYPE) return;
		after(nodeType.prototype, "onNodeCreated", function (this: LGraphNode) {
			stabilize(this);
		});
		after(nodeType.prototype, "onConfigure", function (this: LGraphNode, ..._args: Configure) {
			stabilize(this);
		});
		after(nodeType.prototype, "onConnectionsChange", function (this: LGraphNode, ..._args: ConnectionsChange) {
			if (!app.configuringGraph) setTimeout(() => stabilize(this), 0);
		});
	},
});
