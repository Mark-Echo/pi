import type { AgentTool } from "@earendil-works/pi-agent-core";
import { fauxAssistantMessage, fauxToolCall, type TranscriptContext } from "@earendil-works/pi-ai";
import { clampMaxTokensToContext } from "@earendil-works/pi-ai/api/simple-options";
import type { FauxResponseFactory } from "@earendil-works/pi-ai/compat";
import { Type } from "typebox";
import { afterEach, describe, expect, it } from "vitest";
import { createHarness, getMessageText, type Harness } from "../harness.ts";

// https://github.com/earendil-works/pi/issues/12076
describe("compaction before a tool continuation runs out of output tokens", () => {
	const harnesses: Harness[] = [];

	afterEach(() => {
		while (harnesses.length > 0) {
			harnesses.pop()?.cleanup();
		}
	});

	it.each([
		{ contextWindow: 32_768, maxTokens: 4_096 },
		{ contextWindow: 65_536, maxTokens: 8_192 },
		{ contextWindow: 128_000, maxTokens: 16_384 },
		{ contextWindow: 256_000, maxTokens: 32_768 },
		{ contextWindow: 1_000_000, maxTokens: 32_768 },
	])("reserves $maxTokens output tokens in a $contextWindow-token window", async ({ contextWindow, maxTokens }) => {
		const toolResult = "x".repeat(Math.floor((contextWindow - 2_000) / 3) * 4);
		let toolCalls = 0;
		const tool: AgentTool = {
			name: "read_data",
			label: "Read data",
			description: "Read one batch",
			parameters: Type.Object({}),
			execute: async () => {
				toolCalls++;
				return { content: [{ type: "text", text: toolResult }], details: {} };
			},
		};
		const harness = await createHarness({
			models: [{ id: "faux-1", contextWindow, maxTokens }],
			settings: { compaction: { keepRecentTokens: contextWindow, reserveTokens: 16_384 } },
			tools: [tool],
		});
		harnesses.push(harness);
		let continuationMaxTokens: number | undefined;
		let continuationToolResults: string[] = [];
		let continuationSummary: string | undefined;
		const respond: FauxResponseFactory = (context, _options, _state, model) => {
			const toolResults = context.messages.filter((message) => message.role === "toolResult");
			if (toolResults.length === 0) {
				return fauxAssistantMessage("Read two batches. Finish after reviewing the last batch.");
			}
			continuationMaxTokens = clampMaxTokensToContext(model, context, model.maxTokens);
			continuationToolResults = toolResults.map(getMessageText);
			continuationSummary = context.messages.map(getMessageText).find((text) => text.includes("Read two batches."));
			return fauxAssistantMessage("done");
		};
		harness.setResponses([
			fauxAssistantMessage(fauxToolCall(tool.name, {}), { stopReason: "toolUse" }),
			fauxAssistantMessage(fauxToolCall(tool.name, {}), { stopReason: "toolUse" }),
			fauxAssistantMessage(fauxToolCall(tool.name, {}), { stopReason: "toolUse" }),
			respond,
			respond,
		]);

		await harness.session.prompt("Read three batches, then report back.");

		expect(continuationMaxTokens).toBe(maxTokens);
		expect(continuationSummary).toContain("Read two batches.");
		expect(continuationToolResults).toEqual([toolResult]);
		expect(toolCalls).toBe(3);
		expect(harness.faux.state.callCount).toBe(5);
		expect(harness.session.getLastAssistantText()).toBe("done");
	});

	it("reports insufficient output room when a single oversized prompt has no cut point", async () => {
		const harness = await createHarness({
			models: [{ id: "faux-1", contextWindow: 32_768, maxTokens: 4_096 }],
		});
		harnesses.push(harness);
		harness.setResponses([fauxAssistantMessage("unexpected request")]);

		await harness.session.prompt("x".repeat(31_000 * 4));

		expect(harness.faux.state.callCount).toBe(0);
		expect(harness.eventsOfType("compaction_start")).toHaveLength(0);
		expect(harness.session.messages.at(-1)).toMatchObject({
			role: "assistant",
			stopReason: "error",
			errorMessage: expect.stringContaining("Shorten the input or switch to a model with a larger context window"),
		});
	});

	it("chooses a later cut when the retained tail covers all history after a tool call", async () => {
		const previousPrompt = `Previous task: ${"x".repeat(16_000)}`;
		const currentPrompt = `Write the note once: ${"y".repeat(16_000)}`;
		let writes = 0;
		let usageApplied = false;
		const tool: AgentTool = {
			name: "write_note",
			label: "Write note",
			description: "Writes one note",
			parameters: Type.Object({}),
			execute: async () => {
				writes++;
				return { content: [{ type: "text", text: "Note saved." }], details: {} };
			},
		};
		const harness = await createHarness({
			models: [{ id: "faux-1", contextWindow: 128_000, maxTokens: 16_384 }],
			settings: { compaction: { keepRecentTokens: 64_000, reserveTokens: 16_384 } },
			tools: [tool],
			extensionFactories: [
				(pi) => {
					pi.on("context_with_system", (event) => {
						const toolResult = event.messages.findLast((message) => message.role === "toolResult");
						if (
							!toolResult ||
							!event.messages.some((message) => getMessageText(message).startsWith("Previous task:"))
						) {
							return;
						}
						usageApplied = true;
						// Reproduce provider usage that exceeds the local text estimate.
						return {
							messages: event.messages.map((message) =>
								message.role === "assistant" && message.content.some((block) => block.type === "toolCall")
									? {
											...message,
											timestamp: toolResult.timestamp,
											usage: { ...message.usage, input: 110_000, totalTokens: 110_000 },
										}
									: message,
							),
						};
					});
				},
			],
		});
		harnesses.push(harness);
		let continuation: TranscriptContext | undefined;
		let continuationMaxTokens: number | undefined;
		harness.setResponses([
			fauxAssistantMessage("Earlier task completed."),
			fauxAssistantMessage(fauxToolCall(tool.name, {}, { id: "note-write" }), { stopReason: "toolUse" }),
			fauxAssistantMessage("Summary of the earlier request."),
			(context, _options, _state, model) => {
				continuation = context;
				continuationMaxTokens = clampMaxTokensToContext(model, context, model.maxTokens);
				return fauxAssistantMessage("The note was saved.");
			},
		]);
		await harness.session.prompt(previousPrompt);
		await harness.session.prompt(currentPrompt);

		expect(usageApplied).toBe(true);
		expect(harness.eventsOfType("compaction_start")).toHaveLength(1);
		expect(continuationMaxTokens).toBe(16_384);
		expect(continuation?.messages.some((message) => getMessageText(message) === previousPrompt)).toBe(false);
		expect(continuation?.messages.some((message) => getMessageText(message) === currentPrompt)).toBe(true);
		expect(continuation?.messages).toContainEqual(
			expect.objectContaining({ role: "toolResult", toolCallId: "note-write" }),
		);
		expect(
			continuation?.messages.some(
				(message) =>
					message.role === "assistant" &&
					message.content.some((block) => block.type === "toolCall" && block.id === "note-write"),
			),
		).toBe(true);
		expect(writes).toBe(1);
		expect(harness.session.getLastAssistantText()).toBe("The note was saved.");
	});

	it("uses the context extension's shorter prompt when checking output room", async () => {
		let contextCalls = 0;
		const harness = await createHarness({
			models: [{ id: "faux-1", contextWindow: 32_768, maxTokens: 4_096 }],
			extensionFactories: [
				(pi) => {
					pi.on("context", (event) => {
						contextCalls++;
						return {
							messages: event.messages.map((message) =>
								message.role === "user" ? { ...message, content: "short prompt" } : message,
							),
						};
					});
				},
			],
		});
		harnesses.push(harness);
		let sentPrompt: string | undefined;
		harness.setResponses([
			(context) => {
				sentPrompt = getMessageText(context.messages.findLast((message) => message.role === "user"));
				return fauxAssistantMessage("done");
			},
		]);

		await harness.session.prompt("x".repeat(31_000 * 4));

		expect(contextCalls).toBe(1);
		expect(sentPrompt).toBe("short prompt");
		expect(harness.faux.state.callCount).toBe(1);
		expect(harness.eventsOfType("compaction_start")).toHaveLength(0);
		expect(harness.session.getLastAssistantText()).toBe("done");
	});

	it("checks the output room after a context extension adds content", async () => {
		const harness = await createHarness({
			models: [{ id: "faux-1", contextWindow: 32_768, maxTokens: 4_096 }],
			extensionFactories: [
				(pi) => {
					pi.on("context", (event) => ({
						messages: [
							...event.messages,
							{ role: "user", content: "x".repeat(31_000 * 4), timestamp: Date.now() },
						],
					}));
				},
			],
		});
		harnesses.push(harness);

		await harness.session.prompt("Read the extension context.");

		expect(harness.faux.state.callCount).toBe(0);
		expect(harness.session.messages.at(-1)).toMatchObject({
			role: "assistant",
			stopReason: "error",
			errorMessage: expect.stringContaining("Shorten the input or switch to a model with a larger context window"),
		});
	});
});
