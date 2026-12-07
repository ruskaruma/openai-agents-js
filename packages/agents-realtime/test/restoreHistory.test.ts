import { UserError } from '@openai/agents-core';
import type { WebSocket } from '@openai/agents-realtime/_shims';
import { describe, expect, it, vi } from 'vitest';

import {
  OpenAIRealtimeWebSocket,
  RealtimeAgent,
  RealtimeSession,
  tool,
} from '../src';
import type { RealtimeItem } from '../src/items';

// Restoring relies on the base transport turning server events into history items, which
// ScriptedRealtimeTransport bypasses, so these tests run the WebSocket transport on a fake socket.
class FakeSocket extends EventTarget {
  readyState = 1;
  sent: any[] = [];
  #lastItemId: string | null = null;

  // Makes the server close the connection, or reject the item, when an output is created.
  constructor(private readonly failOutput?: 'close' | 'error') {
    super();
  }

  send(data: string) {
    const event = JSON.parse(data);
    this.sent.push(event);
    if (event.type !== 'conversation.item.create' || this.readyState !== 1) {
      return;
    }
    if (event.item.type === 'function_call_output' && this.failOutput) {
      if (this.failOutput === 'close') {
        this.readyState = 3;
        queueMicrotask(() => this.dispatchEvent(new Event('close')));
      } else {
        this.serverSends({
          type: 'error',
          error: { message: 'Bad output.', event_id: event.event_id },
        });
      }
      return;
    }
    this.serverSends({
      type: 'conversation.item.added',
      item: { id: 'item_server_output', ...event.item },
    });
  }

  serverSends(event: Record<string, any>) {
    if (event.type === 'conversation.item.added') {
      event = { ...event, previous_item_id: this.#lastItemId };
      this.#lastItemId = event.item.id;
    }
    queueMicrotask(() =>
      this.dispatchEvent(
        new MessageEvent('message', { data: JSON.stringify(event) }),
      ),
    );
  }

  close() {
    this.readyState = 3;
    this.dispatchEvent(new Event('close'));
  }
}

// Each connect() uses the next socket.
async function connect(...sockets: FakeSocket[]) {
  const execute = vi.fn(async () => 'RF-58213');
  const issueRefund = tool({
    name: 'issue_refund',
    description: 'Issue a refund for an order.',
    parameters: {
      type: 'object',
      properties: { order_id: { type: 'string' } },
      required: ['order_id'],
      additionalProperties: false,
    },
    strict: true,
    execute,
  });
  const session = new RealtimeSession(
    new RealtimeAgent({ name: 'Support', tools: [issueRefund] }),
    {
      transport: new OpenAIRealtimeWebSocket({
        createWebSocket: async () => sockets.shift() as unknown as WebSocket,
        skipOpenEventListeners: true,
      }),
    },
  );
  const socket = sockets[0];
  await session.connect({ apiKey: 'test-key' });
  socket.sent.length = 0;
  return { session, execute };
}

const message = (itemId: string, role: 'user' | 'assistant', text: string) =>
  ({
    itemId,
    type: 'message',
    role,
    status: 'completed',
    content: [{ type: role === 'user' ? 'input_text' : 'output_text', text }],
  }) as RealtimeItem;

const lookupCall: RealtimeItem = {
  itemId: 'item_lookup',
  type: 'function_call',
  callId: 'call_lookup',
  outputItemId: 'item_lookup_output',
  status: 'completed',
  name: 'lookup_order',
  arguments: '{"order_id":"A1042"}',
  output: '{"status":"delivered"}',
};

const refundCall: RealtimeItem = {
  itemId: 'item_refund',
  type: 'function_call',
  callId: 'call_refund',
  outputItemId: 'item_refund_output',
  status: 'completed',
  name: 'issue_refund',
  arguments: '{"order_id":"A1042"}',
  output: 'RF-58213',
};

const saved: RealtimeItem[] = [
  message('item_user', 'user', 'My order arrived damaged.'),
  lookupCall,
  refundCall,
  message('item_answer', 'assistant', 'Your refund is on its way.'),
];

const restored = [
  { ...saved[0], previousItemId: null },
  lookupCall,
  refundCall,
  { ...saved[3], previousItemId: 'item_refund_output' },
];

const createdItems = (socket: FakeSocket) =>
  socket.sent
    .filter((event) => event.type === 'conversation.item.create')
    .map((event) => event.item);

describe('RealtimeSession.restoreHistory', () => {
  it('keeps the call ID and output item ID of a live tool call in history', async () => {
    const socket = new FakeSocket();
    const { session, execute } = await connect(socket);

    socket.serverSends({
      type: 'response.output_item.done',
      response_id: 'resp_1',
      output_index: 0,
      item: {
        id: 'item_call',
        type: 'function_call',
        status: 'completed',
        call_id: 'call_refund',
        name: 'issue_refund',
        arguments: '{"order_id":"A1042"}',
      },
    });

    await vi.waitFor(() =>
      expect(session.history).toEqual([
        {
          itemId: 'item_call',
          type: 'function_call',
          callId: 'call_refund',
          outputItemId: 'item_server_output',
          status: 'completed',
          name: 'issue_refund',
          arguments: '{"order_id":"A1042"}',
          output: 'RF-58213',
        },
      ]),
    );
    expect(execute).toHaveBeenCalledTimes(1);
    session.close();
  });

  it('restores each call and its output once, with the original IDs, without running the tool', async () => {
    const socket = new FakeSocket();
    const { session, execute } = await connect(socket);

    await session.restoreHistory(saved);

    expect(createdItems(socket)).toEqual([
      expect.objectContaining({ type: 'message', id: 'item_user' }),
      {
        type: 'function_call',
        id: 'item_lookup',
        call_id: 'call_lookup',
        name: 'lookup_order',
        arguments: '{"order_id":"A1042"}',
      },
      {
        type: 'function_call_output',
        id: 'item_lookup_output',
        call_id: 'call_lookup',
        output: '{"status":"delivered"}',
      },
      {
        type: 'function_call',
        id: 'item_refund',
        call_id: 'call_refund',
        name: 'issue_refund',
        arguments: '{"order_id":"A1042"}',
      },
      {
        type: 'function_call_output',
        id: 'item_refund_output',
        call_id: 'call_refund',
        output: 'RF-58213',
      },
      expect.objectContaining({ type: 'message', id: 'item_answer' }),
    ]);
    expect(socket.sent.map((event) => event.type)).toEqual(
      Array(6).fill('conversation.item.create'),
    );
    expect(session.history).toEqual(restored);
    expect(execute).not.toHaveBeenCalled();

    await expect(session.restoreHistory(saved)).rejects.toThrow(UserError);
    expect(createdItems(socket)).toHaveLength(6);
    session.close();
  });

  it('rejects when the connection drops between a call and its output, so the app discards the conversation and restores again', async () => {
    const next = new FakeSocket();
    const { session, execute } = await connect(new FakeSocket('close'), next);

    await expect(session.restoreHistory(saved)).rejects.toThrow(
      'The connection closed before restoreHistory() finished, so discard this conversation.',
    );
    expect(session.history.some((item) => item.type === 'function_call')).toBe(
      false,
    );

    session.close();
    await session.connect({ apiKey: 'test-key' });
    await session.restoreHistory(saved);

    expect(session.history).toEqual(restored);
    expect(createdItems(next)).toHaveLength(6);
    expect(execute).not.toHaveBeenCalled();
    session.close();
  });

  it('rejects when the server rejects a restored item, and refuses another restore on that connection', async () => {
    const socket = new FakeSocket('error');
    const { session } = await connect(socket);
    session.on('error', () => {});

    await expect(session.restoreHistory([refundCall])).rejects.toThrow(
      'The server rejected an item from restoreHistory(), so discard this conversation: Bad output.',
    );
    expect(session.history).toEqual([]);
    const sent = socket.sent.length;
    await expect(session.restoreHistory([refundCall])).rejects.toThrow(
      UserError,
    );
    expect(socket.sent).toHaveLength(sent);
    session.close();
  });

  it('still resolves when a history listener throws, and reports the error', async () => {
    const socket = new FakeSocket();
    const { session } = await connect(socket);
    const errors: unknown[] = [];
    session.on('error', (event) => errors.push(event.error));
    session.on('history_added', (item) => {
      if (item.type === 'function_call') {
        throw new Error('listener failed');
      }
    });

    await session.restoreHistory(saved.slice(0, 3));

    expect(session.history).toEqual(restored.slice(0, 3));
    expect(errors).toEqual([
      new Error('listener failed'),
      new Error('listener failed'),
    ]);
    session.close();
  });

  it('sends nothing for history it cannot restore', async () => {
    const socket = new FakeSocket();
    const { session } = await connect(socket);
    const unrestorable: [RealtimeItem[], string][] = [
      [
        [
          saved[0],
          { ...refundCall, callId: undefined, outputItemId: undefined },
        ],
        'Supply the missing IDs before restoring',
      ],
      [
        [saved[0], { ...refundCall, outputItemId: undefined }],
        'Supply the missing IDs before restoring',
      ],
      [
        [
          saved[0],
          {
            ...refundCall,
            status: 'in_progress',
            output: null,
            outputItemId: undefined,
          },
        ],
        'did not complete with an output. Remove it before restoring.',
      ],
      [
        [saved[0], { ...refundCall, outputItemId: 'item_user' }],
        'found item ID item_user more than once',
      ],
      [
        [
          {
            ...saved[0],
            content: [{ type: 'input_audio', audio: null, transcript: 'Hi.' }],
          } as RealtimeItem,
        ],
        'Convert its transcript to input_text content',
      ],
      [
        [
          {
            ...saved[3],
            content: [{ type: 'output_audio', transcript: 'Done.' }],
          } as RealtimeItem,
        ],
        'Convert its transcript to output_text content',
      ],
      [
        [
          saved[0],
          {
            itemId: 'item_mcp',
            type: 'mcp_call',
            status: 'completed',
            name: 'search_orders',
            arguments: '{}',
            output: '[]',
          },
        ],
        "cannot restore 'mcp_call' item item_mcp",
      ],
    ];

    for (const [history, error] of unrestorable) {
      await expect(session.restoreHistory(history)).rejects.toThrow(error);
    }
    await session.restoreHistory([]);
    expect(socket.sent).toEqual([]);

    await session.restoreHistory(saved);
    expect(session.history).toEqual(restored);
    session.close();
  });
});
