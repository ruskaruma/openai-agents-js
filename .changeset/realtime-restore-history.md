---
'@openai/agents-realtime': patch
---

feat(realtime): add RealtimeSession.restoreHistory() to restore saved history with completed function calls into a fresh conversation (#645). Completed function call history items now include callId, and outputItemId once the server confirms the output, which emits one more history_updated event per completed call; updateHistory() now rejects a function call item that lacks the callId or outputItemId the session holds for it, such as a copy taken before the output was confirmed or rebuilt from older fields.
