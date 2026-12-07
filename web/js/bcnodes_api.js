import { api } from "../../../scripts/api.js";
// JSON calls to the pack's own server routes, shared by the downloader and the Process Monitor.
// GET without a body, POST with one; a non-2xx answer throws with the server's `error` text and its
// HTTP `status`.
export async function callJson(path, body) {
    const res = await api.fetchApi(path, {
        method: body === undefined ? "GET" : "POST",
        headers: { "Content-Type": "application/json" },
        body: body === undefined ? undefined : JSON.stringify(body),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
        const error = typeof data === "object" && data !== null && "error" in data ? data.error : undefined;
        const message = typeof error === "string" ? error : `${res.status} ${res.statusText}`;
        throw Object.assign(new Error(message), { status: res.status });
    }
    return data;
}
