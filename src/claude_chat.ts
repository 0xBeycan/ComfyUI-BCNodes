import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { callJson } from "./bcnodes_api.js";
import { errorText, isRecord, isString } from "./narrow.js";

// Claude Chat: the Claude tab of ComfyUI's sidebar. A chat with Claude through the Messages API and the key set in
// Settings -> BCNodes -> Claude; it touches no node and no workflow. Sessions live on the server
// (pipelines/claude/chat.py, the routes in nodes/claude.py): pick one, start one, delete one; each has its model,
// effort, max_tokens and system prompt. Enter sends (Shift+Enter: a new line); images are pasted, dropped or picked.
// The answer streams in (NDJSON); Stop ends the request, and a turn that did not end is not saved: its text and
// images come back to the input. Answers render as Markdown through the frontend's own renderer (sanitized).

const BASE = "/bcnodes/claude/chats";

// The routes' answers (pipelines/claude/chat.py), checked as they arrive.
type Attachment = { media_type: string; data: string };
type Block = { type: string; text?: string; thinking?: string; source?: Attachment; from?: string; to?: string };
type Message = { role: string; content: Block[] };
type Usage = {
	input_tokens: number;
	output_tokens: number;
	cache_read_input_tokens: number;
	cache_creation_input_tokens: number;
};
type Turn = { model: string; stop_reason: string | null; usage: Usage };
type Summary = { id: string; title: string; model: string; updated: number };
type Settings = { model: string; effort: string; max_tokens: number; system: string };
type Session = Summary & Settings & { messages: Message[]; turns: Turn[] };
type Options = { models: string[]; efforts: string[]; max_tokens: number; default_max_tokens: number };

const isNumber = (v: unknown): v is number => typeof v === "number";

// data[key] when check passes, else an error naming the key.
function field<T>(data: unknown, key: string, check: (v: unknown) => v is T): T {
	const value = isRecord(data) ? data[key] : undefined;
	if (!check(value)) throw new Error(`Claude Chat: the server's answer has no valid ${key}`);
	return value;
}

function listOf<T>(data: unknown, key: string, parse: (v: unknown) => T): T[] {
	return field(data, key, (v: unknown): v is unknown[] => Array.isArray(v)).map(parse);
}

// A content block: its type, and the fields of the types shown (text, thinking, an image's source, a fallback's
// models) where they are there.
function block(v: unknown): Block {
	const b = isRecord(v) ? v : {};
	const model = (side: unknown) => (isRecord(side) && isString(side.model) ? side.model : undefined);
	const source = b.source;
	return {
		type: field(v, "type", isString),
		text: isString(b.text) ? b.text : undefined,
		thinking: isString(b.thinking) ? b.thinking : undefined,
		source:
			isRecord(source) && isString(source.media_type) && isString(source.data)
				? { media_type: source.media_type, data: source.data }
				: undefined,
		from: model(b.from),
		to: model(b.to),
	};
}

const message = (v: unknown): Message => ({ role: field(v, "role", isString), content: listOf(v, "content", block) });

const turn = (v: unknown): Turn => {
	const usage = field(v, "usage", isRecord);
	return {
		model: field(v, "model", isString),
		stop_reason: field(v, "stop_reason", (s: unknown): s is string | null => s === null || isString(s)),
		usage: {
			input_tokens: field(usage, "input_tokens", isNumber),
			output_tokens: field(usage, "output_tokens", isNumber),
			cache_read_input_tokens: field(usage, "cache_read_input_tokens", isNumber),
			cache_creation_input_tokens: field(usage, "cache_creation_input_tokens", isNumber),
		},
	};
};

const summary = (v: unknown): Summary => ({
	id: field(v, "id", isString),
	title: field(v, "title", isString),
	model: field(v, "model", isString),
	updated: field(v, "updated", isNumber),
});

const session = (v: unknown): Session => ({
	...summary(v),
	effort: field(v, "effort", isString),
	max_tokens: field(v, "max_tokens", isNumber),
	system: field(v, "system", isString),
	messages: listOf(v, "messages", message),
	turns: listOf(v, "turns", turn),
});

const strings = (v: unknown, key: string): string[] => listOf(v, key, (s) => field({ s }, "s", isString));

const options = (v: unknown): Options => ({
	models: strings(v, "models"),
	efforts: strings(v, "efforts"),
	max_tokens: field(v, "max_tokens", isNumber),
	default_max_tokens: field(v, "default_max_tokens", isNumber),
});

type State = {
	sessions: Summary[];
	options: Options | null;
	current: Session | null;
	attachments: Attachment[];
	controller: AbortController | null;
};
const state: State = { sessions: [], options: null, current: null, attachments: [], controller: null };

type Ui = {
	header: HTMLDivElement;
	settings: HTMLDetailsElement;
	messages: HTMLDivElement;
	thumbs: HTMLDivElement;
	input: HTMLTextAreaElement;
	send: HTMLButtonElement;
	draft: Settings | null;
};
let ui: Ui | null = null;

const css = `
.bc-chat{display:flex;flex-direction:column;height:100%;gap:6px;padding:8px;box-sizing:border-box;font-size:13px;color:var(--fg-color,#ddd)}
.bc-chat select,.bc-chat input,.bc-chat textarea{background:var(--comfy-input-bg,#222);color:var(--input-text,#ddd);border:1px solid var(--border-color,#444);border-radius:4px;padding:4px 6px;font:inherit}
.bc-chat button{background:var(--comfy-input-bg,#333);color:var(--input-text,#ddd);border:1px solid var(--border-color,#555);border-radius:4px;padding:4px 10px;cursor:pointer}
.bc-chat button:disabled{opacity:.5;cursor:default}
.bc-chat .row{display:flex;gap:6px;align-items:center}
.bc-chat .row select{flex:1;min-width:0}
.bc-chat details.settings{border:1px solid var(--border-color,#444);border-radius:4px;padding:4px 6px}
.bc-chat details.settings label{display:block;margin:4px 0 2px;opacity:.75;font-size:12px}
.bc-chat details.settings textarea{width:100%;box-sizing:border-box;min-height:60px;resize:vertical}
.bc-chat .messages{flex:1;overflow-y:auto;display:flex;flex-direction:column;gap:8px;padding-right:2px}
.bc-chat .msg{border-radius:6px;padding:6px 8px;overflow-wrap:anywhere}
.bc-chat .msg.user{background:var(--comfy-input-bg,#2a2a2a);white-space:pre-wrap;align-self:flex-end;max-width:92%}
.bc-chat .msg.assistant{border:1px solid var(--border-color,#3a3a3a)}
.bc-chat .msg.assistant pre{overflow-x:auto;background:rgba(0,0,0,.25);padding:6px;border-radius:4px}
.bc-chat .msg.assistant p{margin:.3em 0}
.bc-chat .msg details{opacity:.75;margin-bottom:4px}
.bc-chat .msg details div{white-space:pre-wrap;font-size:12px}
.bc-chat .meta{font-size:11px;opacity:.6;margin-top:4px}
.bc-chat .error{color:#e57373;white-space:pre-wrap}
.bc-chat .thumbs{display:flex;gap:4px;flex-wrap:wrap}
.bc-chat .thumbs img{height:56px;border-radius:4px;border:1px solid var(--border-color,#444)}
.bc-chat .thumbs span{position:relative}
.bc-chat .thumbs b{position:absolute;top:-4px;right:-4px;background:#000;border-radius:8px;padding:0 5px;cursor:pointer;font-size:11px}
.bc-chat textarea.input{width:100%;box-sizing:border-box;min-height:64px;resize:vertical}
`;

function el<K extends keyof HTMLElementTagNameMap>(
	tag: K,
	cls?: string | null,
	text?: string,
): HTMLElementTagNameMap[K] {
	const e = document.createElement(tag);
	if (cls) e.className = cls;
	if (text !== undefined) e.textContent = text;
	return e;
}

function markdown(text: string): HTMLDivElement {
	const div = el("div");
	const manager = app.extensionManager;
	if (manager?.renderMarkdownToHtml) div.innerHTML = manager.renderMarkdownToHtml(text);
	else div.textContent = text;
	return div;
}

function select(values: readonly string[], value: string, onChange: (value: string) => void): HTMLSelectElement {
	const s = el("select");
	for (const v of values) s.appendChild(Object.assign(el("option", null, String(v)), { value: String(v) }));
	s.value = String(value);
	s.onchange = () => onChange(s.value);
	return s;
}

// --- server calls ------------------------------------------------------------------------------------------

async function loadList(): Promise<void> {
	const res = await callJson(BASE);
	state.sessions = listOf(res, "sessions", summary);
	state.options = options(res);
}

async function open(id: string | null): Promise<void> {
	state.current = id ? session(await callJson(`${BASE}/${id}`)) : null;
	render();
}

async function change(key: keyof Settings, value: string | number): Promise<void> {
	if (!state.current) return; // applied when the first message creates the session
	state.current = session(await callJson(`${BASE}/${state.current.id}`, { [key]: value }));
	await loadList();
	renderHeader();
}

// --- rendering ---------------------------------------------------------------------------------------------

function sessionTitle(s: Summary): string {
	return s.title || `New chat (${new Date(s.updated * 1000).toLocaleString()})`;
}

function renderHeader(): void {
	if (!ui) return;
	const first: Summary = { id: "", title: "— new chat —", model: "", updated: 0 };
	const sessions = [first, ...state.sessions];
	const pick = select(
		sessions.map((s) => s.id),
		state.current?.id ?? "",
		(id) => {
			open(id).catch(showError);
		},
	);
	[...pick.options].forEach((o, i) => {
		const s = sessions[i];
		o.textContent = i && s ? sessionTitle(s) : first.title;
	});
	const del = el("button", null, "Delete");
	del.disabled = !state.current;
	del.onclick = async () => {
		if (del.dataset.armed !== "1") {
			del.dataset.armed = "1";
			del.textContent = "Sure?";
			setTimeout(() => {
				del.dataset.armed = "";
				del.textContent = "Delete";
			}, 3000);
			return;
		}
		if (!state.current) return;
		await callJson(`${BASE}/${state.current.id}/delete`, {});
		await loadList();
		await open(null);
	};
	ui.header.replaceChildren(pick, del);
	renderSettings();
}

function renderSettings(): void {
	const o = state.options;
	const draft = ui?.draft;
	const s = state.current ?? draft;
	if (!ui || !o || !s) return;
	const box = ui.settings;
	box.replaceChildren(el("summary", null, `Settings — ${s.model}, effort ${s.effort}`));
	const field = (label: string, control: HTMLElement) => box.append(el("label", null, label), control);
	const set = (key: keyof Settings) => (value: string | number) => {
		if (state.current) change(key, value).catch(showError);
		else if (draft) {
			Object.assign(draft, { [key]: value });
			renderSettings();
		}
	};
	field("Model", select(o.models, s.model, set("model")));
	field("Effort", select(o.efforts, s.effort, set("effort")));
	const max = Object.assign(el("input"), {
		type: "number",
		min: "1",
		max: String(o.max_tokens),
		value: String(s.max_tokens),
	});
	max.onchange = () => set("max_tokens")(Math.max(1, Math.min(o.max_tokens, parseInt(max.value, 10) || 1)));
	field("max_tokens (thinking and answer)", max);
	const system = Object.assign(el("textarea"), { value: s.system, placeholder: "No system prompt" });
	system.onchange = () => set("system")(system.value);
	field("System prompt", system);
}

function userBubble(content: readonly Block[]): HTMLDivElement {
	const bubble = el("div", "msg user");
	const images = content.filter((b) => b.type === "image");
	if (images.length) {
		const thumbs = el("div", "thumbs");
		for (const b of images)
			thumbs.appendChild(Object.assign(el("img"), { src: `data:${b.source?.media_type};base64,${b.source?.data}` }));
		bubble.appendChild(thumbs);
	}
	const text = content.filter((b) => b.type === "text" && !(images.length > 1 && /^Image \d+:$/.test(b.text ?? "")));
	if (text.length) bubble.appendChild(document.createTextNode(text.map((b) => b.text).join("\n")));
	return bubble;
}

function turnMeta(turn: Turn): string {
	const u = turn.usage;
	const cache =
		u.cache_read_input_tokens || u.cache_creation_input_tokens
			? ` (cache read ${u.cache_read_input_tokens}, written ${u.cache_creation_input_tokens})`
			: "";
	const stop = turn.stop_reason === "end_turn" ? "" : ` · stopped: ${turn.stop_reason}`;
	return `${turn.model} · in ${u.input_tokens}${cache} · out ${u.output_tokens}${stop}`;
}

function assistantBubble(content: readonly Block[], turn: Turn | undefined): HTMLDivElement {
	const bubble = el("div", "msg assistant");
	const thinking = content
		.filter((b) => b.type === "thinking" && b.thinking)
		.map((b) => b.thinking)
		.join("\n\n");
	if (thinking) {
		const d = el("details");
		d.append(el("summary", null, "Thinking"), el("div", null, thinking));
		bubble.appendChild(d);
	}
	for (const b of content) {
		if (b.type === "fallback") bubble.appendChild(el("div", "meta", `${b.from} declined; ${b.to} answered`));
	}
	bubble.appendChild(
		markdown(
			content
				.filter((b) => b.type === "text")
				.map((b) => b.text)
				.join(""),
		),
	);
	if (turn) bubble.appendChild(el("div", "meta", turnMeta(turn)));
	return bubble;
}

function renderMessages(): void {
	if (!ui) return;
	const messages = ui.messages;
	messages.replaceChildren();
	const current = state.current;
	(current?.messages ?? []).forEach((m, i) => {
		messages.appendChild(
			m.role === "user" ? userBubble(m.content) : assistantBubble(m.content, current?.turns[(i - 1) / 2]),
		);
	});
	if (!current?.messages.length)
		messages.appendChild(el("div", "meta", "Ask Claude anything. Billed to your Anthropic API key per token."));
	messages.scrollTop = messages.scrollHeight;
}

function renderAttachments(): void {
	if (!ui) return;
	ui.thumbs.replaceChildren(
		...state.attachments.map((a, i) => {
			const wrap = el("span");
			const x = el("b", null, "×");
			x.onclick = () => {
				state.attachments.splice(i, 1);
				renderAttachments();
			};
			wrap.append(Object.assign(el("img"), { src: `data:${a.media_type};base64,${a.data}` }), x);
			return wrap;
		}),
	);
}

function render(): void {
	renderHeader();
	renderMessages();
	renderAttachments();
	setBusy(!!state.controller);
}

function showError(e: unknown): void {
	ui?.messages.appendChild(el("div", "msg error", errorText(e)));
	ui?.messages.scrollTo(0, ui.messages.scrollHeight);
}

function setBusy(busy: boolean): void {
	if (ui) ui.send.textContent = busy ? "Stop" : "Send";
}

// --- attachments -------------------------------------------------------------------------------------------

function addFiles(files: Iterable<File | null>): void {
	for (const file of files) {
		if (!file?.type.startsWith("image/")) continue;
		const reader = new FileReader();
		reader.onload = () => {
			const url = typeof reader.result === "string" ? reader.result : ""; // readAsDataURL's result is a string
			const [head = "", data = ""] = url.split(",", 2);
			state.attachments.push({ media_type: head.slice(5, head.indexOf(";")), data });
			renderAttachments();
		};
		reader.readAsDataURL(file);
	}
}

// --- a turn ------------------------------------------------------------------------------------------------

// One line of the answer's stream (pipelines/claude/chat.send's events).
type ChatEvent = { type: string; text: string; from: string; to: string; error: string };

function chatEvent(line: string): ChatEvent {
	const event: unknown = JSON.parse(line);
	const text = (key: string) => {
		const value = isRecord(event) ? event[key] : undefined;
		return isString(value) ? value : "";
	};
	return { type: text("type"), text: text("text"), from: text("from"), to: text("to"), error: text("error") };
}

async function send(): Promise<void> {
	if (state.controller) return state.controller.abort();
	const u = ui;
	if (!u) return;
	const text = u.input.value;
	const images = state.attachments;
	if (!text.trim() && !images.length) return;
	try {
		if (!state.current) {
			state.current = session(await callJson(BASE, { ...u.draft }));
			await loadList();
			renderHeader();
		}
	} catch (e) {
		return showError(e);
	}
	const current = state.current;
	if (!current) return;
	u.input.value = "";
	state.attachments = [];
	renderAttachments();
	u.messages.querySelector(".meta:only-child")?.remove();
	const userEl = userBubble([...images.map((a) => ({ type: "image", source: a })), { type: "text", text }]);
	u.messages.appendChild(userEl);
	const bubble = el("div", "msg assistant");
	const thinking = el("details");
	const thinkingText = el("div");
	thinking.append(el("summary", null, "Thinking…"), thinkingText);
	const answer = el("div");
	bubble.append(answer);
	u.messages.appendChild(bubble);
	let answerText = "";
	let pending = false;
	const paint = () => {
		pending = false;
		answer.replaceChildren(markdown(answerText));
		u.messages.scrollTop = u.messages.scrollHeight;
	};
	const restore = () => {
		userEl.remove();
		u.input.value = text;
		state.attachments = images;
		renderAttachments();
	};
	const controller = new AbortController();
	state.controller = controller;
	setBusy(true);
	let outcome: ChatEvent | null = null;
	try {
		const res = await api.fetchApi(`${BASE}/${current.id}/send`, {
			method: "POST",
			headers: { "Content-Type": "application/json" },
			body: JSON.stringify({ text, images }),
			signal: controller.signal,
		});
		if (!res.body) throw new Error("The server's answer has no body; nothing was saved.");
		const reader = res.body.getReader();
		const decoder = new TextDecoder();
		let buf = "";
		for (;;) {
			const { value, done } = await reader.read();
			if (done) break;
			buf += decoder.decode(value, { stream: true });
			let nl;
			while ((nl = buf.indexOf("\n")) >= 0) {
				const event = chatEvent(buf.slice(0, nl));
				buf = buf.slice(nl + 1);
				if (event.type === "text") {
					answerText += event.text;
					if (!pending) {
						pending = true;
						requestAnimationFrame(paint);
					}
				} else if (event.type === "thinking") {
					if (!thinking.isConnected) bubble.prepend(thinking);
					thinkingText.textContent += event.text;
				} else if (event.type === "fallback") {
					bubble.appendChild(el("div", "meta", `${event.from} declined; ${event.to} answered`));
				} else if (event.type === "done" || event.type === "error") {
					outcome = event;
				}
			}
		}
		if (!outcome) throw new Error("The connection ended before the answer did; nothing was saved.");
		if (outcome.type === "error") {
			bubble.remove();
			restore();
			showError(outcome.error);
		} else {
			await loadList();
			await open(current.id);
		}
	} catch (e) {
		bubble.remove();
		restore();
		if (isRecord(e) && e.name === "AbortError") showError("Stopped; nothing was saved.");
		else showError(e);
	} finally {
		state.controller = null;
		setBusy(false);
	}
}

// --- mount -------------------------------------------------------------------------------------------------

async function mount(root: HTMLElement): Promise<void> {
	if (!document.getElementById("bc-chat-css"))
		document.head.appendChild(Object.assign(el("style"), { id: "bc-chat-css", textContent: css }));
	const box = el("div", "bc-chat");
	const u: Ui = {
		header: el("div", "row"),
		settings: el("details", "settings"),
		messages: el("div", "messages"),
		thumbs: el("div", "thumbs"),
		input: Object.assign(el("textarea", "input"), {
			placeholder: "Message Claude (Enter to send, Shift+Enter for a new line; paste or drop images)",
		}),
		send: el("button", null, "Send"),
		draft: null,
	};
	ui = u;
	const picker = Object.assign(el("input"), { type: "file", accept: "image/*", multiple: true, hidden: true });
	picker.onchange = () => {
		addFiles(picker.files ?? []);
		picker.value = "";
	};
	const attach = el("button", null, "Image");
	attach.onclick = () => picker.click();
	u.send.onclick = () => send();
	u.input.onkeydown = (e) => {
		if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
			e.preventDefault();
			void send();
		}
	};
	u.input.onpaste = (e) => {
		const files = [...(e.clipboardData?.items ?? [])].filter((i) => i.kind === "file").map((i) => i.getAsFile());
		if (files.some((f) => f?.type.startsWith("image/"))) {
			e.preventDefault();
			addFiles(files);
		}
	};
	box.ondragover = (e) => e.preventDefault();
	box.ondrop = (e) => {
		e.preventDefault();
		addFiles(e.dataTransfer?.files ?? []);
	};
	const actions = el("div", "row");
	const spacer = el("span", "meta", "");
	actions.append(attach, picker, spacer, u.send);
	spacer.style.flex = "1";
	box.append(u.header, u.settings, u.messages, u.thumbs, u.input, actions);
	root.replaceChildren(box);
	try {
		await loadList();
		const o = state.options;
		if (!o) return;
		u.draft = { model: o.models[0] ?? "", effort: "high", max_tokens: o.default_max_tokens, system: "" };
		const keep = state.current?.id ?? state.sessions[0]?.id;
		await open(keep && state.sessions.some((s) => s.id === keep) ? keep : null);
	} catch (e) {
		showError(e);
	}
}

app.registerExtension({
	name: "BCNodes.ClaudeChat",
	setup() {
		app.extensionManager?.registerSidebarTab?.({
			id: "bcnodes-claude-chat",
			icon: "pi pi-comments",
			title: "Claude",
			tooltip: "Claude Chat (your Anthropic API key, Settings -> BCNodes -> Claude)",
			type: "custom",
			render: (root) => {
				void mount(root);
			},
		});
	},
});
