import { describe, expect, it } from "vitest";
import { stream as streamOpenAICompletions } from "../src/api/openai-completions.ts";
import type { AssistantMessage, Model, TranscriptContext } from "../src/types.ts";
import { normalizeContext } from "../src/utils/transcript.ts";

// Provider quirks on the openai-completions path when NetMind proxies DeepSeek:
//  1. DSML tool-call markup leaks into reasoning_content.
//  2. finish_reason says "tool_calls" even when the "call" was only that markup.
//  3. The visible answer arrives inside reasoning_content behind a section marker.
//  4. Those markers are sometimes Chinese and glued to the following text.
// Ported from ~/.pi/patches/{strip-dsml-markup,translate-chinese-keywords}.sh.

const FW_BAR = "\uFF5C";
const DSML_GLUED = `${FW_BAR}${FW_BAR}DSML${FW_BAR}${FW_BAR}tool_calls>`;
const DSML_BLOCK = `<${FW_BAR}DSML${FW_BAR}invoke name="x">`;

const model: Model<"openai-completions"> = {
	id: "deepseek-v4-pro",
	name: "DeepSeek V4 Pro",
	api: "openai-completions",
	provider: "netmind",
	baseUrl: "https://upstream.test/v1",
	reasoning: true,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 100_000,
	maxTokens: 8_000,
};

const context: TranscriptContext = normalizeContext({
	messages: [{ role: "user", content: "hello", timestamp: 1 }],
});

const sse = (data: unknown) => `data: ${JSON.stringify(data)}\n\n`;

function chunk(delta: object, finishReason: string | null = null): string {
	return sse({
		id: "chatcmpl-dsml",
		object: "chat.completion.chunk",
		created: 0,
		model: model.id,
		choices: [{ index: 0, delta, finish_reason: finishReason }],
	});
}

/** A fetch whose response streams the given SSE events. */
function sseFetch(...events: string[]): typeof fetch {
	return async () => {
		const body = new ReadableStream<Uint8Array>({
			start(controller) {
				const encoder = new TextEncoder();
				for (const event of events) controller.enqueue(encoder.encode(event));
				controller.enqueue(encoder.encode("data: [DONE]\n\n"));
				controller.close();
			},
		});
		return new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } });
	};
}

async function run(...events: string[]): Promise<AssistantMessage> {
	return streamOpenAICompletions(model, context, {
		apiKey: "test-key",
		fetch: sseFetch(...events),
	}).result();
}

const thinkingOf = (message: AssistantMessage) =>
	message.content
		.filter((block) => block.type === "thinking")
		.map((block) => (block as { thinking: string }).thinking)
		.join("");

const textOf = (message: AssistantMessage) =>
	message.content
		.filter((block) => block.type === "text")
		.map((block) => (block as { text: string }).text)
		.join("");

describe("DeepSeek stream normalization", () => {
	it("strips DSML markup glued inline to reasoning content", async () => {
		const message = await run(
			chunk({ reasoning_content: `Still working. ${DSML_GLUED}Now done.` }),
			chunk({}, "stop"),
		);
		const thinking = thinkingOf(message);
		expect(thinking).not.toContain(FW_BAR);
		expect(thinking).toContain("Still working.");
		expect(thinking).toContain("Now done.");
	});

	it("strips a complete DSML block tag that arrives in one delta", async () => {
		const message = await run(chunk({ reasoning_content: `${DSML_BLOCK}Answer body.` }), chunk({}, "stop"));
		const thinking = thinkingOf(message);
		expect(thinking).not.toContain(FW_BAR);
		expect(thinking).not.toContain("invoke");
		expect(thinking).toContain("Answer body.");
	});

	// A delta split that falls between the DSML bars and the tag name used to leave an
	// orphan "<｜DSML" fragment: per-delta stripping consumed the closing half, and the
	// block-level pass could not match the leftover either. splitDsmlTail() now holds
	// an unclosed opener back until the delta that completes it arrives.
	it("never orphans a fragment when the tag is split at any offset", async () => {
		const whole = `Still working. ${DSML_BLOCK}Now done.`;
		for (let index = 1; index < whole.length; index++) {
			const message = await run(
				chunk({ reasoning_content: whole.slice(0, index) }),
				chunk({ reasoning_content: whole.slice(index) }),
				chunk({}, "stop"),
			);
			const thinking = thinkingOf(message);
			const where = `split at ${index}`;
			expect(thinking, where).not.toContain(FW_BAR);
			expect(thinking, where).not.toContain("\uFF1C");
			expect(thinking, where).toContain("Still working.");
			expect(thinking, where).toContain("Now done.");
		}
	});

	it("never orphans a fragment when the tag streams one character per delta", async () => {
		const whole = `Thinking. ${DSML_GLUED}Answer follows.`;
		const message = await run(...[...whole].map((char) => chunk({ reasoning_content: char })), chunk({}, "stop"));
		const thinking = thinkingOf(message);
		expect(thinking).not.toContain(FW_BAR);
		expect(thinking).toContain("Thinking.");
		expect(thinking).toContain("Answer follows.");
	});

	it("downgrades a phantom toolUse to stop instead of hanging", async () => {
		const message = await run(
			chunk({ reasoning_content: `I will call a tool. ${DSML_GLUED}` }),
			chunk({}, "tool_calls"),
		);
		expect(message.stopReason).toBe("stop");
		expect(message.content.some((block) => block.type === "toolCall")).toBe(false);
	});

	it("keeps a real tool call as toolUse", async () => {
		const message = await run(
			chunk({
				tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "bash", arguments: "{}" } }],
			}),
			chunk({}, "tool_calls"),
		);
		expect(message.stopReason).toBe("toolUse");
		expect(message.content.some((block) => block.type === "toolCall")).toBe(true);
	});

	it("moves the visible answer out of reasoning behind an English marker", async () => {
		const message = await run(
			chunk({ reasoning_content: "thinking\nConsidering options.\nresponse\nHello there." }),
			chunk({}, "stop"),
		);
		expect(textOf(message)).toContain("Hello there.");
		expect(thinkingOf(message)).not.toContain("Hello there.");
	});

	it("translates Chinese section markers and still splits the answer out", async () => {
		const message = await run(
			chunk({ reasoning_content: "思考\nConsidering options.\n响应\nChinese answer." }),
			chunk({}, "stop"),
		);
		const thinking = thinkingOf(message);
		expect(textOf(message)).toContain("Chinese answer.");
		expect(thinking).not.toContain("Chinese answer.");
		expect(thinking).not.toMatch(/[\u54cd\u5e94\u601d\u8003]/);
	});

	it("leaves ordinary content untouched", async () => {
		const message = await run(chunk({ content: "Plain answer." }), chunk({}, "stop"));
		expect(textOf(message)).toBe("Plain answer.");
		expect(message.stopReason).toBe("stop");
	});
});
