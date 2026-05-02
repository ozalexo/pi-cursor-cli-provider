/**
 * Pi Cursor Provider Extension
 *
 * Routes Pi model requests through the Cursor Agent CLI (`agent`) so that any
 * active Cursor subscription can be used from inside Pi.
 *
 * Authentication is handled by the CLI itself — run `agent login` (or set the
 * CURSOR_API_KEY environment variable) before using this provider.
 *
 * Configuration env vars:
 *   CURSOR_AGENT_PATH   Path to the Cursor Agent CLI binary (default: "agent")
 *   CURSOR_API_KEY      API key for Cursor (used by the agent subprocess if set)
 */

import { spawn } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import type {
    Api,
    AssistantMessage,
    AssistantMessageEventStream,
    Context,
    ImageContent,
    Model,
    SimpleStreamOptions,
    TextContent,
    ThinkingContent,
} from "@mariozechner/pi-ai";
import { createAssistantMessageEventStream } from "@mariozechner/pi-ai";
import type { ExtensionAPI, ExtensionContext } from "@mariozechner/pi-coding-agent";
import { runAgentModels, STATIC_MODELS, toCursorId, toProviderModels } from "./models.js";
import { type CursorToolCallPayload, renderCompletedToolCall, setRendererTheme } from "./renderer.js";

// ---------------------------------------------------------------------------
// Prompt serialisation
// Serialises the Pi context into a single text prompt for the CLI.
// The first Cursor CLI invocation receives the full Pi context. Once we have
// a Cursor chat session id, later invocations resume that chat and only send
// the latest user prompt.
// ---------------------------------------------------------------------------

const CURSOR_SESSION_ENTRY_TYPE = "cursor-cli-session";
const DEFAULT_CURSOR_AGENT_PATH = "agent";

const LOG_PREFIX = "[pi-cursor-cli-provider]";

function logExtensionError(scope: string, error: unknown): void {
    const message = error instanceof Error ? error.message : String(error);
    if (error instanceof Error && error.stack) {
        console.error(`${LOG_PREFIX} ${scope}: ${message}\n${error.stack}`);
    } else {
        console.error(`${LOG_PREFIX} ${scope}: ${message}`);
    }
}

function getCursorAgentPath(): string {
    return process.env.CURSOR_AGENT_PATH ?? process.env.AGENT_PATH ?? DEFAULT_CURSOR_AGENT_PATH;
}

interface CursorSessionEntryData {
    cursorSessionId: string | null;
}

interface CursorSessionState {
    current: string | undefined;
    persisted: string | null;
    pending: string | null | undefined;
}

interface PromptTempFiles {
    dir: string | null;
    imageCount: number;
}

const MIME_TYPE_TO_EXTENSION: Record<string, string> = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
    "image/svg+xml": "svg",
    "image/bmp": "bmp",
    "image/tiff": "tiff",
};

function stripDataUrlPrefix(data: string): string {
    return data.replace(/^data:[^;]+;base64,/, "").replace(/\s+/g, "");
}

function getImageExtension(mimeType: string): string {
    return MIME_TYPE_TO_EXTENSION[mimeType] ?? "bin";
}

async function ensurePromptTempDir(state: PromptTempFiles): Promise<string> {
    if (state.dir) return state.dir;
    state.dir = await mkdtemp(join(tmpdir(), "pi-cursor-cli-images-"));
    return state.dir;
}

async function cleanupPromptTempFiles(state: PromptTempFiles): Promise<void> {
    if (!state.dir) return;
    const dir = state.dir;
    state.dir = null;
    await rm(dir, { recursive: true, force: true });
}

async function imageBlockToPromptText(block: ImageContent, state: PromptTempFiles): Promise<string> {
    try {
        const dir = await ensurePromptTempDir(state);
        state.imageCount += 1;
        const extension = getImageExtension(block.mimeType);
        const path = join(dir, `image-${state.imageCount}.${extension}`);
        const data = stripDataUrlPrefix(block.data);
        await writeFile(path, Buffer.from(data, "base64"));
        return path;
    } catch (error) {
        const reason = error instanceof Error ? error.message : String(error);
        throw new Error(`Failed to save image (${block.mimeType}) to a temporary file for Cursor CLI: ${reason}`);
    }
}

async function contentBlockToText(block: TextContent | ImageContent, state: PromptTempFiles): Promise<string> {
    if (block.type === "text") return block.text;
    return imageBlockToPromptText(block, state);
}

async function serializeContentBlocks(blocks: (TextContent | ImageContent)[], state: PromptTempFiles): Promise<string> {
    const lines: string[] = [];
    for (const block of blocks) {
        lines.push(await contentBlockToText(block, state));
    }
    return lines.join("\n");
}

async function serializeMessageContent(
    content: string | (TextContent | ImageContent)[],
    state: PromptTempFiles,
): Promise<string> {
    if (typeof content === "string") return content;
    return serializeContentBlocks(content, state);
}

async function serializeContext(context: Context, state: PromptTempFiles): Promise<string> {
    const lines: string[] = [];

    if (context.systemPrompt) {
        lines.push(`[System]\n${context.systemPrompt}\n`);
    }

    for (const msg of context.messages) {
        if (msg.role === "user") {
            const text = await serializeMessageContent(msg.content, state);
            lines.push(`[User]\n${text}`);
        } else if (msg.role === "assistant") {
            const text = msg.content
                .filter((c): c is TextContent => c.type === "text")
                .map((c) => c.text)
                .join("\n");
            if (text.trim()) {
                lines.push(`[Assistant]\n${text}`);
            }
        } else if (msg.role === "toolResult") {
            const text = await serializeContentBlocks(msg.content, state);
            if (text.trim()) {
                lines.push(`[Tool result: ${msg.toolName}]\n${text}`);
            }
        }
    }

    return lines.join("\n\n");
}

async function serializeLatestUserPrompt(context: Context, state: PromptTempFiles): Promise<string> {
    for (let i = context.messages.length - 1; i >= 0; i -= 1) {
        const message = context.messages[i];
        if (message.role !== "user") continue;
        return serializeMessageContent(message.content, state);
    }
    return serializeContext(context, state);
}

function restoreCursorSessionId(ctx: ExtensionContext): string | undefined {
    let cursorSessionId: string | undefined;

    for (const entry of ctx.sessionManager.getBranch()) {
        if (entry.type !== "custom" || entry.customType !== CURSOR_SESSION_ENTRY_TYPE) {
            continue;
        }

        const data = entry.data as CursorSessionEntryData | undefined;
        const value = data?.cursorSessionId;
        cursorSessionId = typeof value === "string" && value.trim() ? value : undefined;
    }

    return cursorSessionId;
}

function persistCursorSessionId(
    pi: ExtensionAPI,
    state: CursorSessionState,
    cursorSessionId: string | undefined,
): void {
    const nextPersisted = cursorSessionId ?? null;
    if (state.persisted === nextPersisted) return;

    pi.appendEntry<CursorSessionEntryData>(CURSOR_SESSION_ENTRY_TYPE, {
        cursorSessionId: nextPersisted,
    });
    state.persisted = nextPersisted;
}

function syncCursorSessionState(ctx: ExtensionContext, state: CursorSessionState): string | undefined {
    const restored = restoreCursorSessionId(ctx);
    state.current = restored;
    state.persisted = restored ?? null;
    state.pending = undefined;
    return restored;
}

// ---------------------------------------------------------------------------
// NDJSON event types — Cursor CLI stream-json shape
// ---------------------------------------------------------------------------

interface CursorAssistantEvent {
    type: "assistant";
    message: {
        role: "assistant";
        content: Array<{ type: "text"; text: string }>;
    };
    session_id: string;
}

interface CursorToolCallEvent {
    type: "tool_call";
    subtype: "started" | "completed";
    /** The outer object has exactly one key: the tool name (e.g. "shellToolCall"). */
    tool_call: Record<string, CursorToolCallPayload>;
}

interface CursorThinkingEvent {
    type: "thinking";
    subtype: "delta" | "completed";
    text?: string;
}

/** Token breakdown from Cursor CLI `stream-json` final `result` event */
interface CursorStreamUsage {
    inputTokens?: number;
    outputTokens?: number;
    cacheReadTokens?: number;
    cacheWriteTokens?: number;
}

interface CursorResultEvent {
    type: "result";
    subtype: string;
    duration_ms: number;
    duration_api_ms?: number;
    usage?: CursorStreamUsage;
}

/** Maps Cursor CLI usage into Pi `AssistantMessage.usage` (cost stays unknown → zeros). */
function applyCursorStreamUsage(
    target: AssistantMessage["usage"],
    raw: CursorStreamUsage,
): void {
    const input = raw.inputTokens ?? 0;
    const outputTok = raw.outputTokens ?? 0;
    const cacheRead = raw.cacheReadTokens ?? 0;
    const cacheWrite = raw.cacheWriteTokens ?? 0;
    const totalTokens = input + outputTok + cacheRead + cacheWrite;

    target.input = input;
    target.output = outputTok;
    target.cacheRead = cacheRead;
    target.cacheWrite = cacheWrite;
    target.totalTokens = totalTokens;
}

interface CursorEventBase {
    type: string;
    session_id?: string;
}

type CursorStreamEvent =
    | CursorAssistantEvent
    | CursorThinkingEvent
    | CursorToolCallEvent
    | CursorResultEvent
    | CursorEventBase;

function parseLine(line: string): CursorStreamEvent | null {
    const trimmed = line.trim();
    if (!trimmed) return null;
    try {
        return JSON.parse(trimmed) as CursorStreamEvent;
    } catch {
        return null;
    }
}

function getCursorSessionId(event: CursorStreamEvent): string | undefined {
    const sessionId = (event as CursorEventBase).session_id;
    return typeof sessionId === "string" && sessionId.trim() ? sessionId : undefined;
}

// ---------------------------------------------------------------------------
// streamSimple — the custom backend for the cursor provider
// ---------------------------------------------------------------------------

function createStreamCursorCli(cursorSessionState: CursorSessionState) {
    return function streamCursorCli(
        model: Model<Api>,
        context: Context,
        options?: SimpleStreamOptions,
    ): AssistantMessageEventStream {
        const stream = createAssistantMessageEventStream();

        (async () => {
            const startTime = Date.now();
            let firstTokenTime: number | undefined;

            const output: AssistantMessage & {
                duration?: number;
                ttft?: number;
            } = {
                role: "assistant",
                content: [],
                api: model.api,
                provider: model.provider,
                model: model.id,
                usage: {
                    input: 0,
                    output: 0,
                    cacheRead: 0,
                    cacheWrite: 0,
                    totalTokens: 0,
                    cost: {
                        input: 0,
                        output: 0,
                        cacheRead: 0,
                        cacheWrite: 0,
                        total: 0,
                    },
                },
                stopReason: "stop",
                timestamp: Date.now(),
            };

            const setTiming = () => {
                output.duration = Date.now() - startTime;
                output.ttft = firstTokenTime != null ? firstTokenTime - startTime : undefined;
            };

            let streamEnded = false;
            const endStream = () => {
                if (streamEnded) return;
                streamEnded = true;
                stream.end();
            };

            const promptTempFiles: PromptTempFiles = {
                dir: null,
                imageCount: 0,
            };

            try {
                const agentPath = getCursorAgentPath();

                const workspacePath = process.cwd();
                const prompt = cursorSessionState.current
                    ? await serializeLatestUserPrompt(context, promptTempFiles)
                    : await serializeContext(context, promptTempFiles);
                const reasoningLevel = (options as { reasoning?: string })?.reasoning;
                const cliModelId = toCursorId(model.id, reasoningLevel);

                const args = ["--print", "--yolo", "--output-format", "stream-json", "--model", cliModelId];

                if (cursorSessionState.current) {
                    args.push("--resume", cursorSessionState.current);
                }

                args.push("--trust", "--workspace", workspacePath, prompt);

                if (process.env.CURSOR_API_KEY) {
                    args.unshift("--api-key", process.env.CURSOR_API_KEY);
                }

                stream.push({ type: "start", partial: output });

                const child = spawn(agentPath, args, {
                    stdio: ["ignore", "pipe", "pipe"],
                    env: process.env,
                });

                const onAbort = () => {
                    child.kill("SIGTERM");
                };
                options?.signal?.addEventListener("abort", onAbort, {
                    once: true,
                });

                const stderrChunks: string[] = [];
                child.stderr?.on("data", (chunk: Buffer) => {
                    stderrChunks.push(chunk.toString());
                });

                let accumulatedText = "";
                let openBlock:
                    | { type: "text"; block: TextContent; index: number }
                    | {
                          type: "thinking";
                          block: ThinkingContent;
                          index: number;
                      }
                    | null = null;

                const closeOpenBlock = () => {
                    if (!openBlock) return;

                    if (openBlock.type === "text") {
                        stream.push({
                            type: "text_end",
                            contentIndex: openBlock.index,
                            content: openBlock.block.text,
                            partial: output,
                        });
                    } else {
                        stream.push({
                            type: "thinking_end",
                            contentIndex: openBlock.index,
                            content: openBlock.block.thinking,
                            partial: output,
                        });
                    }

                    openBlock = null;
                };

                const ensureTextBlock = (): {
                    block: TextContent;
                    index: number;
                } => {
                    if (openBlock?.type === "text") {
                        return openBlock;
                    }

                    closeOpenBlock();

                    const block: TextContent = { type: "text", text: "" };
                    output.content.push(block);
                    const index = output.content.length - 1;
                    openBlock = { type: "text", block, index };
                    stream.push({
                        type: "text_start",
                        contentIndex: index,
                        partial: output,
                    });

                    return { block, index };
                };

                const ensureThinkingBlock = (): {
                    block: ThinkingContent;
                    index: number;
                } => {
                    if (openBlock?.type === "thinking") {
                        return openBlock;
                    }

                    closeOpenBlock();

                    const block: ThinkingContent = {
                        type: "thinking",
                        thinking: "",
                    };
                    output.content.push(block);
                    const index = output.content.length - 1;
                    openBlock = { type: "thinking", block, index };
                    stream.push({
                        type: "thinking_start",
                        contentIndex: index,
                        partial: output,
                    });

                    return { block, index };
                };

                const appendTextDelta = (delta: string) => {
                    if (!delta) return;
                    if (firstTokenTime === undefined) firstTokenTime = Date.now();
                    const { block, index } = ensureTextBlock();
                    block.text += delta;
                    accumulatedText += delta;
                    stream.push({
                        type: "text_delta",
                        contentIndex: index,
                        delta,
                        partial: output,
                    });
                };

                const appendThinkingDelta = (delta: string) => {
                    if (!delta) return;
                    if (firstTokenTime === undefined) firstTokenTime = Date.now();
                    const { block, index } = ensureThinkingBlock();
                    block.thinking += delta;
                    stream.push({
                        type: "thinking_delta",
                        contentIndex: index,
                        delta,
                        partial: output,
                    });
                };

                const stdout = child.stdout;
                if (!stdout) {
                    throw new Error("Child process has no stdout (expected pipe)");
                }

                let resolveProcessDone: (() => void) | undefined;
                const processDone = new Promise<void>((resolve) => {
                    resolveProcessDone = resolve;

                    child.on("close", (code) => {
                        options?.signal?.removeEventListener("abort", onAbort);

                        closeOpenBlock();

                        if (streamEnded) {
                            resolve();
                            return;
                        }

                        if (options?.signal?.aborted) {
                            output.stopReason = "aborted";
                            setTiming();
                            stream.push({
                                type: "error",
                                reason: "aborted",
                                error: output,
                            });
                            endStream();
                            resolve();
                            return;
                        }

                        if (code !== 0 && !accumulatedText) {
                            const stderr = stderrChunks.join("").trim();
                            output.stopReason = "error";
                            output.errorMessage = stderr || `Cursor CLI exited with code ${code}`;
                            setTiming();
                            stream.push({
                                type: "error",
                                reason: "error",
                                error: output,
                            });
                            endStream();
                            resolve();
                            return;
                        }

                        setTiming();
                        stream.push({
                            type: "done",
                            reason: "stop",
                            message: output,
                        });
                        endStream();
                        resolve();
                    });

                    child.on("error", (err) => {
                        options?.signal?.removeEventListener("abort", onAbort);
                        if (streamEnded) {
                            resolve();
                            return;
                        }
                        output.stopReason = "error";
                        output.errorMessage = err.message;
                        setTiming();
                        stream.push({
                            type: "error",
                            reason: "error",
                            error: output,
                        });
                        endStream();
                        resolve();
                    });
                });

                const rl = createInterface({
                    input: stdout,
                    crlfDelay: Infinity,
                });

                rl.on("line", (line: string) => {
                    try {
                        const event = parseLine(line);
                        if (!event) return;

                        const cursorSessionId = getCursorSessionId(event);
                        if (cursorSessionId) {
                            cursorSessionState.current = cursorSessionId;
                            if (cursorSessionState.persisted !== cursorSessionId) {
                                cursorSessionState.pending = cursorSessionId;
                            }
                        }

                        if (event.type === "assistant") {
                            const ae = event as CursorAssistantEvent;
                            for (const block of ae.message.content) {
                                if (block.type !== "text") continue;
                                if (!block.text.trim()) continue;
                                appendTextDelta(block.text);
                            }
                            return;
                        }

                        if (event.type === "thinking") {
                            const te = event as CursorThinkingEvent;
                            if (te.subtype === "delta") {
                                appendThinkingDelta(te.text ?? "");
                                return;
                            }

                            if (te.subtype === "completed") {
                                if (openBlock?.type === "thinking") {
                                    closeOpenBlock();
                                }
                                return;
                            }
                        }

                        if (event.type === "result") {
                            const re = event as CursorResultEvent;
                            if (re.usage && typeof re.usage === "object") {
                                applyCursorStreamUsage(output.usage, re.usage);
                            }
                            return;
                        }

                        // Pi supports structured toolcall_* events, but Cursor CLI's tool_call
                        // stream is observational: by the time we receive it, Cursor has
                        // already executed the tool. Emitting Pi tool calls here would cause
                        // Pi to execute the same tool again and continue another agent turn.
                        if (event.type === "tool_call") {
                            const tce = event as CursorToolCallEvent;
                            const cliKey = Object.keys(tce.tool_call)[0];
                            if (!cliKey) return;
                            const payload = tce.tool_call[cliKey];
                            if (!payload) return;

                            if (tce.subtype === "completed") {
                                appendTextDelta(renderCompletedToolCall(cliKey, payload));
                            }
                        }
                    } catch (error) {
                        logExtensionError("stream-json line", error);
                        options?.signal?.removeEventListener("abort", onAbort);
                        try {
                            child.kill("SIGTERM");
                        } catch {
                            /* ignore */
                        }
                        closeOpenBlock();
                        output.stopReason = "error";
                        output.errorMessage = error instanceof Error ? error.message : String(error);
                        try {
                            setTiming();
                            stream.push({
                                type: "error",
                                reason: "error",
                                error: output,
                            });
                            endStream();
                        } catch (pushError) {
                            logExtensionError("stream-json line (while emitting error event)", pushError);
                            endStream();
                        }
                        resolveProcessDone?.();
                    }
                });

                await processDone;
            } catch (error) {
                output.stopReason = options?.signal?.aborted ? "aborted" : "error";
                output.errorMessage = error instanceof Error ? error.message : String(error);
                try {
                    setTiming();
                    stream.push({
                        type: "error",
                        reason: output.stopReason,
                        error: output,
                    });
                    endStream();
                } catch (pushError) {
                    logExtensionError("streamCursorCli (while emitting error event)", pushError);
                    endStream();
                }
            } finally {
                try {
                    await cleanupPromptTempFiles(promptTempFiles);
                } catch (error) {
                    logExtensionError("cleanupPromptTempFiles", error);
                }
            }
        })().catch((error) => {
            logExtensionError("streamCursorCli (unhandled rejection)", error);
            try {
                stream.end();
            } catch {
                /* ignore */
            }
        });

        return stream;
    };
}

// ---------------------------------------------------------------------------
// Extension entry point
// ---------------------------------------------------------------------------

export default async function (pi: ExtensionAPI) {
    const agentPath = getCursorAgentPath();
    const cursorSessionState: CursorSessionState = {
        current: undefined,
        persisted: null,
        pending: undefined,
    };

    pi.on("session_start", async (event, ctx) => {
        try {
            setRendererTheme(ctx.ui.theme);

            const restored = syncCursorSessionState(ctx, cursorSessionState);
            if ((event.reason === "new" || event.reason === "fork") && restored) {
                cursorSessionState.current = undefined;
                cursorSessionState.pending = undefined;
                persistCursorSessionId(pi, cursorSessionState, undefined);
            }
        } catch (error) {
            logExtensionError("session_start", error);
        }
    });

    pi.on("session_tree", async (_event, ctx) => {
        try {
            syncCursorSessionState(ctx, cursorSessionState);
        } catch (error) {
            logExtensionError("session_tree", error);
        }
    });

    pi.on("agent_end", async () => {
        try {
            if (cursorSessionState.pending === undefined) return;

            const pending = cursorSessionState.pending;
            cursorSessionState.pending = undefined;
            persistCursorSessionId(pi, cursorSessionState, pending ?? undefined);
        } catch (error) {
            logExtensionError("agent_end", error);
        }
    });

    let modelDefs = STATIC_MODELS;
    try {
        modelDefs = await runAgentModels(agentPath);
    } catch (error) {
        logExtensionError("runAgentModels — Cursor provider not registered", error);
        return;
    }

    pi.registerProvider("cursor", {
        baseUrl: "cli://cursor-agent",
        apiKey: "CURSOR_API_KEY",
        api: "cursor-cli" as Api,
        models: toProviderModels(modelDefs),
        streamSimple: createStreamCursorCli(cursorSessionState),
    });
}
