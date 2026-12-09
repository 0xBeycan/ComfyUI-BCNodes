// Values whose type is known only at run time, narrowed by a check: a route's JSON, an event's detail, a caught
// error. Shared by the downloader, the Process Monitor and Claude Chat. Not an extension: it only exports.

export function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null;
}

export function isString(value: unknown): value is string {
	return typeof value === "string";
}

// value[key], for any value: undefined when value is not an object.
export function prop(value: unknown, key: string): unknown {
	return isRecord(value) ? value[key] : undefined;
}

// value[key] when it is a number, a string or a list; undefined (an empty list) otherwise.
export function num(value: unknown, key: string): number | undefined {
	const v = prop(value, key);
	return typeof v === "number" ? v : undefined;
}

export function str(value: unknown, key: string): string | undefined {
	const v = prop(value, key);
	return isString(v) ? v : undefined;
}

export function list(value: unknown, key: string): unknown[] {
	const v = prop(value, key);
	return Array.isArray(v) ? v : [];
}

// A value as a template literal writes it (a list as its items joined by commas), except an object other than a
// list, which is written as JSON rather than "[object Object]".
export function text(value: unknown): string {
	if (Array.isArray(value)) return value.map((v: unknown) => (v == null ? "" : text(v))).join(",");
	if (isRecord(value)) return JSON.stringify(value);
	return String(value);
}

// A caught error as text: its message, or the value itself.
export function errorText(e: unknown): string {
	return String(isRecord(e) ? (e.message ?? e) : e);
}
