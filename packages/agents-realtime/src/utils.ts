import {
  RealtimeItem,
  RealtimeMcpCallApprovalRequestItem,
  RealtimeMessageItem,
} from './items';
import type { InputAudioTranscriptionCompletedEvent } from './transportLayerEvents';
import METADATA from './metadata';
import { RunToolApprovalItem, UserError } from '@openai/agents-core';
import { RealtimeAgent } from './realtimeAgent';

/**
 * Converts a base64 string to an ArrayBuffer
 * @param {string} base64
 * @returns {ArrayBuffer}
 */
export function base64ToArrayBuffer(base64: string) {
  const binaryString = atob(base64);
  const len = binaryString.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  return bytes.buffer;
}

/**
 * Converts an ArrayBuffer to a base64 string
 * @param {ArrayBuffer} arrayBuffer
 * @returns {string}
 */
export function arrayBufferToBase64(arrayBuffer: ArrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  const chunkSize = 0x8000;
  let binaryString = '';
  // Bound the argument count so large audio buffers do not exceed engine limits.
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binaryString += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binaryString);
}

/**
 * Get the last text from an audio output message
 * @param item
 * @returns
 */
export function getLastTextFromAudioOutputMessage(
  item: unknown,
): string | undefined {
  if (
    typeof item === 'undefined' ||
    item === null ||
    typeof item !== 'object' ||
    !('type' in item) ||
    typeof item.type !== 'string' ||
    !item.type
  ) {
    return undefined;
  }

  if (item.type !== 'message') {
    return undefined;
  }

  if (
    !('content' in item) ||
    !Array.isArray(item.content) ||
    item.content.length < 1
  ) {
    return undefined;
  }

  const lastContentItem = item.content[item.content.length - 1];

  if (
    lastContentItem === null ||
    typeof lastContentItem !== 'object' ||
    !('type' in lastContentItem) ||
    typeof lastContentItem.type !== 'string'
  ) {
    return undefined;
  }

  if (lastContentItem.type === 'output_text') {
    return typeof lastContentItem.text === 'string'
      ? lastContentItem.text
      : undefined;
  }

  if (lastContentItem.type === 'output_audio') {
    return typeof lastContentItem.transcript === 'string'
      ? lastContentItem.transcript
      : undefined;
  }

  return undefined;
}

export type RealtimeHistoryDiff = {
  removals: RealtimeItem[];
  additions: RealtimeItem[];
  updates: RealtimeItem[];
};

function hasAssistantOutputAudio(item: RealtimeItem): boolean {
  return (
    item.type === 'message' &&
    item.role === 'assistant' &&
    item.content.some((entry) => entry.type === 'output_audio')
  );
}

/**
 * Compare two conversation histories to determine the removals, additions, and updates.
 * @param oldHistory - The old history.
 * @param newHistory - The new history.
 * @returns A diff of the two histories.
 */
export function diffRealtimeHistory(
  oldHistory: RealtimeItem[],
  newHistory: RealtimeItem[],
): RealtimeHistoryDiff {
  const removals = oldHistory.filter(
    (item) => !newHistory.some((newItem) => newItem.itemId === item.itemId),
  );
  const additions = newHistory.filter(
    (item) => !oldHistory.some((oldItem) => oldItem.itemId === item.itemId),
  );
  const updates = newHistory.filter((item) =>
    oldHistory.some(
      (oldItem) =>
        oldItem.itemId === item.itemId &&
        JSON.stringify(oldItem) !== JSON.stringify(item),
    ),
  );
  const unsupportedReplay = [...additions, ...updates].find(
    hasAssistantOutputAudio,
  );
  if (unsupportedReplay) {
    throw new UserError(
      `Assistant output_audio history item ${unsupportedReplay.itemId} cannot be replayed through OpenAI Realtime. Convert its transcript to output_text content or remove the item before calling updateHistory().`,
    );
  }
  return {
    removals,
    additions,
    updates,
  };
}

/**
 * Converts saved history into the conversation items that restore it, in order. A completed
 * function call becomes the call followed by its output, both under their original IDs.
 * Throws before anything is sent when an item cannot be restored that way.
 * @param history - The saved history.
 * @returns The conversation items to create.
 */
export function toHistoryRestoreItems(
  history: RealtimeItem[],
): Record<string, any>[] {
  const items: Record<string, any>[] = [];
  for (const item of history) {
    if (hasAssistantOutputAudio(item)) {
      throw new UserError(
        `Assistant output_audio history item ${item.itemId} cannot be replayed through OpenAI Realtime. Convert its transcript to output_text content or remove the item before calling restoreHistory().`,
      );
    }
    // The Realtime API requires audio bytes in input_audio content. History saved without audio
    // (the default) keeps only the transcript.
    if (
      item.type === 'message' &&
      item.role === 'user' &&
      item.content.some((part) => part.type === 'input_audio' && !part.audio)
    ) {
      throw new UserError(
        `User input_audio history item ${item.itemId} has no audio data, so it cannot be replayed through OpenAI Realtime. Convert its transcript to input_text content or remove the item before calling restoreHistory().`,
      );
    }
    if (item.type === 'message') {
      items.push({
        type: 'message',
        id: item.itemId,
        role: item.role,
        content: item.content,
        ...(item.role !== 'system' && item.status
          ? { status: item.status }
          : {}),
      });
    } else if (item.type === 'function_call') {
      if (item.status !== 'completed' || typeof item.output !== 'string') {
        throw new UserError(
          `restoreHistory() cannot restore function call ${item.itemId} because it did not complete with an output. Remove it before restoring. Its tool may already have run, so a tool with side effects needs its own deduplication.`,
        );
      }
      if (!item.callId || !item.outputItemId) {
        throw new UserError(
          `restoreHistory() cannot restore function call ${item.itemId} without both a callId and an outputItemId. Supply the missing IDs before restoring: any unique values of up to 32 characters.`,
        );
      }
      items.push(
        {
          type: 'function_call',
          id: item.itemId,
          call_id: item.callId,
          name: item.name,
          arguments: item.arguments,
        },
        {
          type: 'function_call_output',
          id: item.outputItemId,
          call_id: item.callId,
          output: item.output,
        },
      );
    } else {
      throw new UserError(
        `restoreHistory() cannot restore '${item.type}' item ${item.itemId}. Remove it before restoring.`,
      );
    }
  }
  // Acknowledgements are matched by item ID, so every created item needs its own.
  const ids = new Set<string>();
  for (const item of items) {
    if (ids.has(item.id)) {
      throw new UserError(
        `restoreHistory() found item ID ${item.id} more than once. Every itemId and outputItemId must be unique.`,
      );
    }
    ids.add(item.id);
  }
  return items;
}

/**
 * Check if the browser supports WebRTC.
 * @returns True if WebRTC is supported, false otherwise.
 */
export function hasWebRTCSupport(): boolean {
  if (typeof window === 'undefined') {
    return false;
  }
  return typeof window['RTCPeerConnection'] !== 'undefined';
}

/**
 * Removes the audio data from all content in a message by setting it to null.
 * @param item
 * @returns
 */
export function removeAudioFromContent(
  item: RealtimeMessageItem,
): RealtimeMessageItem {
  if (item.role === 'system') {
    return item;
  }

  if (item.role === 'assistant') {
    return {
      ...item,
      content: item.content.map((entry) => {
        if ((entry as any).type === 'output_audio') {
          return {
            ...entry,
            audio: null,
          };
        }
        return entry;
      }),
    };
  }

  if (item.role === 'user') {
    return {
      ...item,
      content: item.content.map((entry) => {
        if (entry.type === 'input_audio') {
          return {
            ...entry,
            audio: null,
          };
        }
        return entry;
      }),
    };
  }

  return item;
}

// Realtime can resend truncated assistant items without transcripts after an
// interrupt/retrieve cycle. This helper merges those updates with the latest
// known transcript so UIs retain the portion of the message the user already
// heard.
function preserveAssistantAudioTranscripts(
  existing: RealtimeMessageItem,
  incoming: RealtimeMessageItem,
): RealtimeMessageItem {
  if (existing.role !== 'assistant' || incoming.role !== 'assistant') {
    return incoming;
  }

  const mergedContent = incoming.content.map((entry, index) => {
    if (entry.type !== 'output_audio') {
      return entry;
    }

    const transcriptMissing =
      typeof entry.transcript !== 'string' || entry.transcript.length === 0;
    if (!transcriptMissing) {
      return entry;
    }

    const previousEntry = existing.content[index];
    if (
      previousEntry &&
      previousEntry.type === 'output_audio' &&
      typeof previousEntry.transcript === 'string' &&
      previousEntry.transcript.length > 0
    ) {
      return {
        ...entry,
        transcript: previousEntry.transcript,
      };
    }

    return entry;
  });

  return {
    ...incoming,
    content: mergedContent,
  };
}

/**
 * Updates the realtime history array based on the incoming event and options.
 * @param history - The current history array.
 * @param event - The event to process (RealtimeItem).
 * @param shouldIncludeAudioData - Whether to include audio data in message items.
 * @returns The updated history array.
 */
export function updateRealtimeHistory(
  history: RealtimeItem[],
  event: RealtimeItem | InputAudioTranscriptionCompletedEvent,
  shouldIncludeAudioData: boolean,
): RealtimeItem[] {
  // Merge transcript into placeholder input_audio message
  if (event.type === 'conversation.item.input_audio_transcription.completed') {
    return history.map((item) => {
      if (
        item.itemId === event.item_id &&
        item.type === 'message' &&
        'role' in item &&
        item.role === 'user'
      ) {
        const updatedContent = item.content.map((entry: any) => {
          if (entry.type === 'input_audio') {
            return {
              ...entry,
              transcript: event.transcript,
            };
          }
          return entry;
        });

        return {
          ...item,
          content: updatedContent,
          status: 'completed',
        };
      }
      return item;
    });
  }
  const newEvent =
    !shouldIncludeAudioData && event.type === 'message'
      ? removeAudioFromContent(event as any)
      : event;

  const existingIndex = history.findIndex(
    (item) => item.itemId === event.itemId,
  );

  if (existingIndex !== -1) {
    const existingItem = history[existingIndex];
    const mergedEvent =
      newEvent.type === 'message' && existingItem.type === 'message'
        ? preserveAssistantAudioTranscripts(existingItem, newEvent)
        : newEvent;
    // Update existing item
    return history.map((item, idx) => {
      if (idx === existingIndex) {
        return mergedEvent;
      }
      if (!shouldIncludeAudioData && item.type === 'message') {
        return removeAudioFromContent(item as any);
      }
      return item;
    });
  } else if ((event as any).previousItemId === null) {
    // The server reported no predecessor, so the item belongs at the front --
    // this is how a `previous_item_id: 'root'` create comes back. An event that
    // simply omits the field falls through to the append below: absent is not
    // the same claim as first.
    return [newEvent, ...history];
  } else if ((event as any).previousItemId) {
    // Insert after previousItemId if found, else at end
    const prevIndex = history.findIndex(
      (item) => item.itemId === (event as any).previousItemId,
    );
    if (prevIndex !== -1) {
      return [
        ...history.slice(0, prevIndex + 1),
        newEvent,
        ...history.slice(prevIndex + 1),
      ];
    } else {
      return [...history, newEvent];
    }
  } else {
    return [...history, newEvent];
  }
}

/**
 * The headers to use for the Realtime API.
 */
export const HEADERS = {
  'User-Agent': `Agents/JavaScript ${METADATA.version}`,
  'X-OpenAI-Agents-SDK': `openai-agents-sdk.${METADATA.version}`,
};

/**
 * Browser websocket header
 */
export const WEBSOCKET_META = `openai-agents-sdk.${METADATA.version}`;

export function realtimeApprovalItemToApprovalItem(
  agent: RealtimeAgent<any>,
  item: RealtimeMcpCallApprovalRequestItem,
): RunToolApprovalItem {
  const { name, arguments: args, ...rest } = item;
  return new RunToolApprovalItem(
    {
      type: 'hosted_tool_call',
      name,
      arguments: JSON.stringify(args),
      status: 'in_progress',
      providerData: {
        ...rest,
      },
    },
    agent,
  );
}

export function approvalItemToRealtimeApprovalItem(
  item: RunToolApprovalItem,
): RealtimeMcpCallApprovalRequestItem {
  if (
    item.rawItem.type !== 'function_call' &&
    item.rawItem.type !== 'hosted_tool_call'
  ) {
    throw new Error(
      'Invalid approval item type for Realtime MCP approval request',
    );
  }

  const { name, arguments: args, providerData } = item.rawItem;
  const { itemId, serverLabel, ...rest } = providerData ?? {};
  if (!itemId || !serverLabel) {
    throw new Error('Invalid approval item for Realtime MCP approval request');
  }

  return {
    type: 'mcp_approval_request',
    itemId,
    serverLabel,
    ...rest,
    name,
    arguments: args ? JSON.parse(args) : {},
    approved: null,
  } as RealtimeMcpCallApprovalRequestItem;
}
