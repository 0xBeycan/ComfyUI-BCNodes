// The control bar under an image shown over the whole window (Image Comparer's and Batch Gallery's large views) and the
// icon buttons, which Batch Gallery's node uses too; not an extension.

const BAR_H = 44;

export const ICONS = {
	prev: '<path d="M10 3L5 8L10 13" fill="none" stroke="currentColor" stroke-width="1.8"/>',
	next: '<path d="M6 3L11 8L6 13" fill="none" stroke="currentColor" stroke-width="1.8"/>',
	loupe:
		'<circle cx="6.5" cy="6.5" r="4.5" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M10 10L14 14" stroke="currentColor" stroke-width="1.8"/>',
	close: '<path d="M3.5 3.5l9 9M12.5 3.5l-9 9" stroke="currentColor" stroke-width="1.8"/>',
	fullscreen:
		'<path d="M2 5.5V2H5.5M10.5 2H14V5.5M14 10.5V14H10.5M5.5 14H2V10.5" fill="none" stroke="currentColor" stroke-width="1.5"/>',
	check: '<path d="M3 8.5L6.5 12L13 4.5" fill="none" stroke="currentColor" stroke-width="1.8"/>',
};

// An element with inline style, appended to `parent`.
export function element<K extends keyof HTMLElementTagNameMap>(
	tag: K,
	style: Partial<CSSStyleDeclaration>,
	parent?: Element,
): HTMLElementTagNameMap[K] {
	const e = document.createElement(tag);
	Object.assign(e.style, style);
	parent?.append(e);
	return e;
}

export function viewerBar(parent: Element): HTMLDivElement {
	return element(
		"div",
		{
			height: `${BAR_H}px`,
			flex: "none",
			display: "flex",
			alignItems: "center",
			gap: "10px",
			padding: "0 10px",
			background: "#181818",
			borderTop: "1px solid #2a2a2a",
			color: "#bbb",
			font: "12px sans-serif",
			whiteSpace: "nowrap",
		},
		parent,
	);
}

export function iconButton(
	parent: Element,
	title: string,
	icon: keyof typeof ICONS,
	action: () => void,
): HTMLButtonElement {
	const b = element(
		"button",
		{
			width: "30px",
			height: "30px",
			flex: "none",
			display: "flex",
			alignItems: "center",
			justifyContent: "center",
			padding: "0",
			border: "none",
			borderRadius: "4px",
			background: "transparent",
			color: "#ddd",
			cursor: "pointer",
		},
		parent,
	);
	b.title = title;
	b.tabIndex = -1;
	b.innerHTML = `<svg viewBox="0 0 16 16" width="16" height="16">${ICONS[icon]}</svg>`;
	b.addEventListener("mousedown", (e) => e.preventDefault()); // keeps the focus off the button
	b.addEventListener("click", action);
	return b;
}
