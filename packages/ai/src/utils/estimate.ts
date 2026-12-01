import { equal } from "@earendil-works/pi-schema";
import type {
	Api,
	AssistantMessage,
	ImageContent,
	Message,
	Model,
	TextContent,
	TranscriptContext,
	Usage,
} from "../types.ts";
import { isOpenRouterModel } from "./openrouter-cost.ts";
import { getSystemMessageText } from "./text.ts";
import { getCurrentSystemMessage, toToolDeclaration } from "./transcript.ts";

export interface ContextUsageEstimate {
	/** Estimated total context tokens. */
	tokens: number;
	/** Tokens reported by the most recent applicable assistant usage block. */
	usageTokens: number;
	/** Estimated tokens after the most recent applicable assistant usage block. */
	trailingTokens: number;
	/** Index of the applicable message that provided usage, or null when none exists. */
	lastUsageIndex: number | null;
}

const CHARS_PER_TOKEN = 3.5;
const ESTIMATED_IMAGE_CHARS = 4800;
const CONTEXT_SAFETY_TOKENS = 4096;
const OPENROUTER_SAFETY_PERCENT = 15;

/** 反向计算给定输出目标时允许的最大输入，供压缩和最终适配器共用。 */
export function contextInputLimit(model: Model<Api>, output: number): number {
	const endpointLimit = model.maxInputTokens ?? Number.POSITIVE_INFINITY;
	if (model.contextWindow <= 0) return endpointLimit;
	const inputAndMargin = model.contextWindow - output;
	const fixedLimit = inputAndMargin - CONTEXT_SAFETY_TOKENS;
	if (!isOpenRouterModel(model)) return Math.min(endpointLimit, fixedLimit);
	const ratioLimit = Math.floor((inputAndMargin * 100) / (100 + OPENROUTER_SAFETY_PERCENT));
	return Math.min(endpointLimit, fixedLimit, ratioLimit);
}

/** 返回未被最低请求值掩盖的输出空间。零空间必须先压缩会话。 */
export function contextOutputRoom(model: Model<Api>, input: number): number {
	if (model.maxInputTokens !== undefined && input > model.maxInputTokens) return 0;
	if (model.contextWindow <= 0) return Number.POSITIVE_INFINITY;
	const ratioMargin = isOpenRouterModel(model) ? Math.ceil((input * OPENROUTER_SAFETY_PERCENT) / 100) : 0;
	return model.contextWindow - input - Math.max(CONTEXT_SAFETY_TOKENS, ratioMargin);
}

export function calculateContextTokens(usage: Usage): number {
	return usage.totalTokens || usage.input + usage.output + usage.cacheRead + usage.cacheWrite;
}

function safeJsonStringify(value: unknown): string {
	try {
		return JSON.stringify(value) ?? "undefined";
	} catch {
		return "[unserializable]";
	}
}

function estimateTextAndImageContentChars(content: string | Array<TextContent | ImageContent>): number {
	if (typeof content === "string") return content.length;

	let chars = 0;
	for (const block of content) chars += block.type === "text" ? block.text.length : ESTIMATED_IMAGE_CHARS;
	return chars;
}

export function estimateTextTokens(text: string): number {
	return estimateTextTokensFromCharacters(text.length);
}

/** 复用正文估算口径计算尚未拼接的序列化内容。 */
export function estimateTextTokensFromCharacters(characters: number): number {
	return Math.ceil(characters / CHARS_PER_TOKEN);
}

export function estimateTextAndImageContentTokens(content: string | Array<TextContent | ImageContent>): number {
	return Math.ceil(estimateTextAndImageContentChars(content) / CHARS_PER_TOKEN);
}

export function estimateMessageTokens(message: Message): number {
	let chars = 0;

	if (message.role === "system") {
		return (
			estimateTextTokens(getSystemMessageText(message)) +
			estimateToolsTokens(message.toolsAdded) +
			estimateToolsTokens(message.toolsRemoved)
		);
	}
	if (message.role === "user") return estimateTextAndImageContentTokens(message.content);
	if (message.role === "toolResult") return estimateTextAndImageContentTokens(message.content);

	for (const block of message.content) {
		if (block.type === "text") {
			chars += block.text.length;
		} else if (block.type === "thinking") {
			chars += block.thinking.length;
		} else {
			chars += block.name.length + safeJsonStringify(block.arguments).length;
		}
	}
	return Math.ceil(chars / CHARS_PER_TOKEN);
}

function getLastAssistantUsageInfo(
	messages: readonly Message[],
	model?: Pick<Model<Api>, "api" | "id" | "provider">,
): { usage: Usage; index: number } | undefined {
	let latestPrefixTimestamp = Number.NEGATIVE_INFINITY;
	let usageInfo: { usage: Usage; index: number } | undefined;

	for (let i = 0; i < messages.length; i++) {
		const message = messages[i];
		if (message.role === "assistant") {
			const assistant = message as AssistantMessage;
			// A newer prefix message was inserted after this response (for example, a
			// compaction summary), so its usage cannot describe the current prefix.
			const usageAppliesToPrefix = assistant.timestamp >= latestPrefixTimestamp;
			const sameModel =
				!model ||
				(assistant.api === model.api && assistant.provider === model.provider && assistant.model === model.id);
			if (!sameModel) usageInfo = undefined;
			if (
				usageAppliesToPrefix &&
				sameModel &&
				assistant.stopReason !== "aborted" &&
				assistant.stopReason !== "error" &&
				calculateContextTokens(assistant.usage) > 0
			) {
				usageInfo = { usage: assistant.usage, index: i };
			}
		}
		latestPrefixTimestamp = Math.max(latestPrefixTimestamp, message.timestamp);
	}

	return usageInfo;
}

export function estimateContextTokens(
	context: TranscriptContext | readonly Message[],
	model?: Pick<Model<Api>, "api" | "id" | "provider">,
): ContextUsageEstimate {
	const messages = "messages" in context ? context.messages : context;
	const usageInfo = getLastAssistantUsageInfo(messages, model);
	if (usageInfo) {
		const usageTokens = calculateContextTokens(usageInfo.usage);
		let trailingTokens = 0;
		for (let i = usageInfo.index + 1; i < messages.length; i++) {
			trailingTokens += estimateMessageTokens(messages[i]);
		}
		return { tokens: usageTokens + trailingTokens, usageTokens, trailingTokens, lastUsageIndex: usageInfo.index };
	}

	let tokens = 0;
	for (const message of messages) tokens += estimateMessageTokens(message);
	return { tokens, usageTokens: 0, trailingTokens: tokens, lastUsageIndex: null };
}

export interface HistoryCalibration {
	scale: number;
	coveredMessages: ReadonlySet<Message>;
	coveredThrough: number;
}

/** 仅校准 Provider 用量已覆盖的消息，续跑中新到的工具结果独立估算。 */
export function estimateRequestMessage(message: Message, calibration?: HistoryCalibration): number {
	const raw = estimateMessageTokens(message);
	const covered = calibration?.coveredMessages.has(message) || message.timestamp < (calibration?.coveredThrough ?? 0);
	return covered && calibration ? Math.ceil(raw * calibration.scale) : raw;
}

/** 用同模型最近的有效用量校准历史，压缩后仍按原范围计量保留的消息。 */
export function estimateRequestContext(context: TranscriptContext, model: Model<Api>, previous?: HistoryCalibration) {
	const messages = context.messages;
	const system = getCurrentSystemMessage(messages);
	let usageInfo = getLastAssistantUsageInfo(messages, model);
	const lastSystemIndex = messages.findLastIndex((message) => message.role === "system");
	if (usageInfo && lastSystemIndex > usageInfo.index) {
		// Host 恢复会话后会重复声明工具。对折叠系统消息的端点比较实际生效的指令和工具。
		const compat = model.compat;
		const previousSystem = getCurrentSystemMessage(messages.slice(0, usageInfo.index));
		const previousTools = previousSystem?.toolsAdded ?? [];
		const currentTools = system?.toolsAdded ?? [];
		// JSON 持久化会重排 schema 的属性键，比较声明的结构和工具顺序。
		const sameDeclaration = (left: (typeof previousTools)[number], right: (typeof previousTools)[number]) =>
			equal(toToolDeclaration(left), toToolDeclaration(right));
		const midConversationChange =
			compat &&
			"supportsMidConvoSystemMessages" in compat &&
			compat.supportsMidConvoSystemMessages &&
			messages.slice(usageInfo.index + 1).some(
				(message) =>
					message.role === "system" &&
					(message.content.length > 0 ||
						Object.keys(message.sections ?? {}).length > 0 ||
						Boolean(message.toolsRemoved?.length) ||
						message.toolsAdded?.some((tool) => {
							if ("supportsMidConvoToolChanges" in compat && compat.supportsMidConvoToolChanges) return true;
							const previousTool = previousTools.find((previous) => previous.name === tool.name);
							return !previousTool || !sameDeclaration(previousTool, tool);
						})),
			);
		if (
			midConversationChange ||
			(previousSystem ? getSystemMessageText(previousSystem) : "") !==
				(system ? getSystemMessageText(system) : "") ||
			previousTools.length !== currentTools.length ||
			!previousTools.every((tool, index) => sameDeclaration(tool, currentTools[index]))
		) {
			usageInfo = undefined;
		}
	}
	const fixedTokens = system ? estimateMessageTokens(system) : 0;
	if (!usageInfo) {
		const historyTokens = messages.reduce(
			(tokens, message) => tokens + (message.role === "system" ? 0 : estimateRequestMessage(message, previous)),
			0,
		);
		return { tokens: fixedTokens + historyTokens, fixedTokens, calibration: previous };
	}

	let coveredTokens = 0;
	let trailingTokens = 0;
	const coveredMessages = new Set<Message>();
	for (let index = 0; index < messages.length; index++) {
		const message = messages[index];
		if (message.role === "system") continue;
		const tokens = estimateMessageTokens(message);
		if (index <= usageInfo.index) {
			coveredTokens += tokens;
			coveredMessages.add(message);
		} else {
			trailingTokens += tokens;
		}
	}

	const usageTokens = calculateContextTokens(usageInfo.usage);
	const calibration =
		coveredTokens > 0
			? {
					scale: Math.max(1, (usageTokens - fixedTokens) / coveredTokens),
					coveredMessages,
					coveredThrough: messages[usageInfo.index].timestamp,
				}
			: previous;
	return { tokens: Math.max(usageTokens, fixedTokens + coveredTokens) + trailingTokens, fixedTokens, calibration };
}

function estimateToolsTokens(tools: readonly unknown[] | undefined): number {
	if (!tools || tools.length === 0) return 0;
	return estimateTextTokens(safeJsonStringify(tools));
}
