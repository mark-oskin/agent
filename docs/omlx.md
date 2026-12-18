---
title: omlx and other OpenAI-compatible servers
description: Run the agent on omlx, LM Studio, llama.cpp or a hosted API instead of Ollama.
---

# omlx and other OpenAI-compatible servers

Ollama is the default. The agent works the same way on any server that speaks the OpenAI chat-completions API: real tool calls, streaming, the thinking panel, token counts, and a context window read from the server.

## omlx

omlx serves MLX models on Apple silicon.

```text
/set model omlx                  the omlx server on this computer, with the model it has in memory
/set model omlx Qwen4-35B        ...with a model you name
/save                            keep it for next time
```

That is all the setup there is. The agent reads the server's address and API key from omlx's own settings file (`~/.omlx/settings.json`) each time it makes a request, so:

- the key is **not copied** into the agent's settings file, and changing it in omlx needs nothing here;
- the key is only ever sent to that server.

`OMLX_API_KEY` in the environment is used instead when it is set. For an omlx server on another computer, give its address and key: `/set model hosted http://HOST:8000/v1 MODEL API_KEY`.

Once on omlx:

| | |
| --- | --- |
| `/set model NAME` | Another model on the same server (Tab completes the names) |
| `/show models` | The server's models and the context window of each |
| `/show model NAME info` | What the server reports about one model |
| `/set model ollama [NAME]` | Back to Ollama |
| `/usage` | Tokens read and written by the last reply, and how full the window is |

### Context window

The agent uses the window the server reports for the model (`max_model_len`). Some models report a very large one, such as 1,048,576 tokens. A long conversation then grows for a long time before anything is summarised, and each request takes longer to read. To summarise sooner:

```text
/set hosted_context_tokens 65536
```

A size larger than the model has is reduced to the model's own, with a warning.

### Thinking

The `thinking` setting (`off`, `on`, `low`, `medium`, `high`; off at first) is passed to omlx and other local servers as `chat_template_kwargs.enable_thinking`, and a level also as `reasoning_effort`. Setting either yourself with `/set options.NAME` takes precedence.

### Tool calls

Tools are sent as function definitions and the model's calls come back structured, as with Ollama. If a model handles that badly, `/set tool_call_mode json` has it write its action as JSON text.

### Keeping the conversation on the server

By default every model call sends the whole conversation (`/v1/chat/completions`). With a full 250,000-token context that is about a megabyte per call, and a request with many tool calls makes many calls. That costs nothing on the same computer, but it adds up when the server is elsewhere on the network.

```text
/set hosted_api responses
```

This uses `/v1/responses` instead. The server stores each reply, and the next call names it and sends only what was added since: your new message, or the result of a tool. The tool definitions (about 20 KB) still go with every call.

- The whole conversation is sent on the first call, and again whenever the server's copy cannot be continued: after `/compact`, `/clear`, a loaded session, a change of model or tools, or a restart of the agent.
- If the server has dropped the stored reply (it restarted, or made room), the agent sends everything again by itself.
- `thinking` is sent as `reasoning.effort` (`none`, `low`, `medium`, `high`; `on` is `medium`), to any server, local or not.
- Of the generation options, `temperature`, `top_p` and `max_tokens` are sent; the Responses API has no place for the others.

It works with any server whose `/v1/responses` keeps state between calls, wherever it runs. A server that offers the endpoint but keeps nothing answers the second call with an error, and the agent then sends everything on every call, which is slower than `chat`.

## Other servers

```text
/set model hosted http://localhost:1234/v1 MODEL          LM Studio, llama.cpp, vLLM: no key needed
/set model hosted https://api.example.com/v1 MODEL KEY    a hosted API
```

The context window is read from the server's model list when it gives one (`max_model_len`, `context_length`, or llama.cpp's `n_ctx_train`); otherwise 131,072 is assumed, and `hosted_context_tokens` sets it. The thinking setting is not sent to a public hosted API, which would reject fields it does not know.

## What differs from Ollama

- `ollama_context_tokens` and `options.num_ctx` do not apply: the server decides how much it loads; the agent only decides when to summarise.
- Generation options are the OpenAI-style ones (`/set options.temperature 0.2`, `top_p`, `max_tokens`, ...).
- A key given on the `hosted` line is stored in the settings file; `/session save` leaves it out.
