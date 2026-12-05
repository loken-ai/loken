# API

1 process serves 3 APIs: Ollama under `/api`, OpenAI under `/v1`, Messages under `/v1/messages`.
A client written for any of them works unchanged.

Bodies are read as JSON whatever `Content-Type` says.  
Each API answers a malformed body in its own error envelope.

With `[server] require_auth` on, every route needs a key, as `Authorization: Bearer <key>` or `X-API-Key: <key>`.
`/health` and `/ping` need none, and the rate limit skips them.

With `require_auth` off, a browser reaches the API only from this machine:

- A request whose `Origin` is not `localhost`, `127.0.0.1` or `::1`, on any port, answers `403`.
- A request without `Origin` is served.
- A request whose `Host` names neither loopback, the address the daemon listens on, the URL it advertises to its peers nor `public_url` answers `403`.
- A daemon listening on every address answers any address literal.
- CORS grants only the loopback origins, never `*`.

With `require_auth` on, any origin is served, and CORS grants the origins of `allowed_origins`, or every origin when it is empty.

## Ollama surface

| Route | What it does |
|---|---|
| `GET /` | Liveness, as Ollama answers it. |
| `GET /api/version` | The Ollama API level served, with the crate version beside it. |
| `GET /api/tags` | The models on this machine, with the architecture, quantisation and parameter count each header declares. Headers are read once before the port opens, then again only for a changed file. In a cluster, the peers' models follow, each under `node`, and a request naming 1 is forwarded there. A companion file, such as a stored draft, is not listed. |
| `POST /api/show` | A model's details, with a Modelfile synthesised from its blobs. `verbose` adds the vocabulary arrays. A listed checkpoint of another format is shown with the window, format, family and capabilities its files declare. Its `parameter_size` is counted from its shards' headers, an AWQ packed weight at the values it holds. A checkpoint of another quantisation reports `unknown`. |
| `GET /api/ps` | The models resident in memory. `details.running_format` joins with `+` the formats of a language model's per-layer projections, its expert stacks last: `bf16` for a checkpoint served as stored, `q8_0` or `q4_K+q6_K` for one rebuilt to fit. For an image model it joins the formats of the projections of its denoiser. For a speech model it joins the formats of the projections its load built. `size_vram` is the part of `size` the cards hold. A wide-residual model counts the bytes its cards hold: its token mixers and the weights it keeps there. A model still loading is listed with size 0 and a `loading` object holding the `phase` and the `done` and `total` counts the loader reports. Safetensors, fp8 and GGUF loads of a text model count: the first count tensors, the GGUF one counts bytes. The other formats report the phase alone. |
| `POST /api/pull` | Fetch a model. Streams progress unless `stream: false`. |
| `POST /api/push` | Refused: nothing is pushed to a registry. |
| `POST /api/create` | Build a model from blobs uploaded through `/api/blobs`. Template, system, parameters, license and messages become layers of their own. Streams NDJSON. |
| `HEAD /api/blobs/{digest}`, `POST /api/blobs/{digest}` | Check for and upload a blob. |
| `POST /api/copy` | Copy a manifest under a new name. Blobs are shared. |
| `DELETE /api/delete` | Remove a manifest and every blob no manifest names. |
| `POST /api/chat` | Chat. Takes `tools`, `tool_choice`, `think`, `format`, `logprobs`, `top_logprobs`, images, and `audios` (base64 clips) on a user message for a model with the `audio` capability. Returns `thinking` apart from `content`, `done_reason` and the engine's timings. With `think: false` a `<think>` block the model writes stays in `content`, tags included, as in Ollama. |
| `POST /api/generate` | Completion. Renders `system` and `template`, takes `suffix`, `images`, `think`, `logprobs` and `top_logprobs`, returns `context`. Returns `thinking` apart from `response`. With `think: false` a `<think>` block the model writes stays in `response`, tags included, as in Ollama. The images go before the prompt, as on `/api/chat`. A package with no template layer gets the prompt as given, as in Ollama. |
| `POST /api/embed` | Embeddings. Honours `dimensions` and `truncate`. |
| `POST /api/embeddings` | The legacy 1-prompt shape. |

## OpenAI surface

### Language

| Route | What it does |
|---|---|
| `POST /v1/chat/completions`, `POST /api/chat/completions` | Chat. Takes content parts, images, `input_audio` parts, `tools`, `tool_choice`, `parallel_tool_calls`, `response_format`, `reasoning_effort`, `n`, `logprobs`, `top_logprobs`, `logit_bias`, `max_completion_tokens` and [vLLM's extensions](#vllms-extensions). An `input_audio` part is `{"type": "input_audio", "input_audio": {"data": "<base64>", "format": "wav"}}`, in any container the server decodes, for a model with the `audio` capability. A `video_url` part is `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}`, in any container `ffmpeg` reads, for a vision model that reads video. `ffmpeg` and `ffprobe` must be on the PATH. A remote URL answers 400. Returns `reasoning_content` apart from `content`, and `finish_reason`. `usage` carries the reasoning tokens, `accepted_prediction_tokens`, `rejected_prediction_tokens` and the [`loken` object](#per-request-figures). A stop sequence is not part of the text. |
| `POST /v1/chat/completions/batch` | vLLM's batch of conversations. `messages` is a list of conversations, each answered as its own chat completion, 1 choice per conversation. No `stream`, no `tools`, no `n` above 1. |
| `POST /v1/completions` | Text completion. Takes `suffix` (fill-in-the-middle), `echo`, an array of prompts, `logprobs`, `logit_bias`, `response_format` and [vLLM's extensions](#vllms-extensions). `prompt_embeds` sends the prompt as embedding rows of the model's width, in a form listed under [Prompt embeddings](#prompt-embeddings). It is refused while the model batches concurrent requests. |
| `POST /v1/responses` | The Responses API, lowered to a chat completion and lifted back into output items. `GET` and `DELETE /v1/responses/{id}` read and drop a stored response. `previous_response_id` continues one. `input_image` (`image_url` as a base64 data URL, or the `file_id` of an upload) and `input_audio` (`data`, `format`) parts become the `image_url` and `input_audio` parts of a chat completion. Another part type answers 400 naming it. |
| `POST /v1/embeddings` | Embeddings, loading the model on demand. `encoding_format` is `float` or `base64`, `dimensions` cuts the vector. `input` is a string, strings or 1 conversation. `messages` is 1 conversation or a list, as vLLM takes them. A conversation is 1 vector: its text parts joined by newlines, or its single `image_url` part for a CLIP or SigLIP model. The image is a base64 data URL or an http(s) URL from a host in `image_fetch_hosts`. Text beside an image is refused. A CLIP or SigLIP checkpoint is named by its Hugging Face id, such as `openai/clip-vit-large-patch14`. A [multi-vector model](#multi-vector-models) answers one vector per token. See [the embeddings guide](https://loken-ai.github.io/loken/embeddings/). |
| `POST /v1/rerank`, `POST /rerank` | Score documents against a query with a cross-encoder. A model with a 1-label [classification head](#classification-heads) reads each pair together and scores the sigmoid of its logit. A [multi-vector model](#multi-vector-models) ranks by late interaction, for texts and page images. A model that declares `{architecture}.pooling_type` ranks by the cosine of the 2 embeddings. The `instruction` field is ignored for these 2 kinds of model. |
| `POST /v2/rerank` | Cohere's shape. `documents` are strings or `{text}` objects, with `top_n` and `return_documents`. Answers `{id, results, meta}`. |
| `POST /v2/embed` | Cohere's shape. Takes exactly 1 of `texts`, `images` (data URIs) or `inputs` (`content` lists of `text` and `image_url` parts), and `output_dimension`. Answers `embeddings.float`, `embeddings.base64`, `embeddings.int8`, `embeddings.uint8`, `embeddings.binary`, `embeddings.ubinary` as `embedding_types` asks, `float` by default. Images need a CLIP or SigLIP model. |
| `POST /score`, `POST /v1/score` | vLLM's pair scoring: `text_1` against `text_2`, 1 score per pair in `data[].score`. A string is scored against each entry of a list, 2 lists of the same length pair by position. A model with a 1-label [classification head](#classification-heads) scores as a cross-encoder: the pair is read together and the score is the sigmoid of the logit. A [multi-vector model](#multi-vector-models) scores by late interaction, for texts and page images. An embedding model scores the cosine of the 2 embeddings. Another model scores the probability of `yes` against `no` after the reranker prompt. A head with several labels answers 400, as does a model with no head, no pooling and no `yes` and `no` tokens. |
| `POST /classify`, `POST /v1/classify` | vLLM's classification. Takes `model` and `input`, a string or a list of strings. Answers `data[]` with `index`, `label`, `probs` and `num_classes`, from the model's [classification head](#classification-heads). `probs` is the softmax of the logits, the sigmoid for a single label, as the head's [problem type](#classification-heads) says. `label` names the most probable class. A model without a head answers 400, as the other kinds in [Pooling by kind of model](#pooling-by-kind-of-model). `truncate_prompt_tokens` keeps the last k tokens of each input, -1 the model's context. |
| `POST /pooling` | vLLM's pooling shape. `task` is `embed` (the default), `token_embed`, `classify` or `token_classify`. `input` is a string or a list of strings. `embed` answers the pooled vector in `data[].data`, from the embeddings route. `token_embed` answers 1 vector per token as `[[...], ...]`, with `usage.total_tokens` the number of vectors. It also takes `messages`, as `/v1/embeddings` reads them. `classify` answers the class probabilities of each input, as `/classify` gives them. `token_classify` answers the class probabilities of each token. Another task answers 400. [Pooling by kind of model](#pooling-by-kind-of-model) gives what each model serves. |
| `POST /v1/multi-vector` | Jina's multi-vector shape. Takes `model` and `input` (a list of strings, or a list of `{text: ...}` or `{image: ...}` objects). Answers `data[].embeddings` as `[[...], ...]` vectors, one per token. `usage.total_tokens` is the total number of vectors. |
| `POST /tokenize` | vLLM's tokenizer. Takes a `prompt`, or chat `messages` rendered by the model's template (`add_generation_prompt`, `continue_final_message`, `chat_template_kwargs`, `tools`), with `add_special_tokens` and `return_token_strs`. Answers `count`, `max_model_len`, `tokens`, `token_strs`. |
| `POST /detokenize` | `tokens` back to `prompt`, special tokens kept. |
| `POST /invocations` | SageMaker's route, as vLLM serves it. A body with `messages` goes to chat, `prompt` to completions, `input` to embeddings. |
| `POST /v1/forecast` | Continue a time series with a forecaster checkpoint. Takes `model`, `series` (numbers, `null` for a missing point), `horizon` (steps, up to what the checkpoint answers) and optional `quantiles` (levels, interpolated linearly between the checkpoint's own). A checkpoint that reads covariates also takes `past_covariates` (rows as long as `series`), `known_covariates` (rows covering `series` and the horizon) and their `categorical_` forms, whose values are strings or numbers. Each covariate field is an array of rows or an object of named rows. Answers `median` and `quantiles[].{level, values}`, 1 value per future step. Runs on a card when one has room, else on the host. |
| `GET /v1/models` | The models on this machine with `max_model_len`, the widest window each takes, then the peers' models with the holder as `owned_by`. A request is served with the window its prompt and `max_tokens` need, up to that limit, and a window that must grow at least doubles. Answers in the Messages API's shape to a client sending its version header. |
| `GET /v1/models/{id}`, `DELETE /v1/models/{id}` | 1 model. Ids may contain slashes. |
| `POST /v1/moderations` | Category scores from the configured classifier, with the family's own labels under `hazards`. 501 until `moderation_model` is set. |

### Prompt embeddings

`prompt_embeds` on `/v1/completions` takes a base64 string, an array of base64 strings, or an array of rows of numbers.

An array of strings gives 1 prompt each and is answered as an array of prompts.

The first bytes of a base64 payload select its form:

| Form | First bytes | Width | Dtypes |
|---|---|---|---|
| loken's format | `00 00 C0 FF 4C 4B 45 4D` | in the header | float32, float16, bfloat16 |
| `torch.save` of 1 tensor, as vLLM clients send it | `PK 03 04` | the tensor's last dimension | float32, float16, bfloat16, float64 |
| bare little-endian f32, as `/v1/embeddings` returns them | anything else | the model's | float32 |

Every form is refused with a 400 naming the fault in 2 cases.  
Before a value is converted, when the rows are not the model's width or fill the served context window.  
After, when a value is not finite.

#### loken's format

Little-endian throughout:

| Offset | Bytes | Field |
|---|---|---|
| 0 | 8 | magic `00 00 C0 FF 4C 4B 45 4D`. Its first 4 bytes are an f32 NaN, which a bare f32 payload may not carry, so the 2 forms never collide |
| 8 | 2 | version, `1` |
| 10 | 1 | dtype: `0` float32, `1` float16, `2` bfloat16 |
| 11 | 1 | reserved, `0` |
| 12 | 4 | rows (u32) |
| 16 | 4 | width (u32) |
| 20 | 4 | reserved, `0` |
| 24 | rows x width x dtype size | values, row after row |
| end, 4 | 4 | CRC-32 of every byte before it (zlib's `crc32`) |

A payload whose length is not exactly 28 bytes plus the values is refused as truncated or padded.  
A payload whose CRC-32 does not match, header included, is refused as corrupted.

A 256 MiB request body carries about 24,000 rows of width 4096 in float16 or bfloat16, and 12,000 in float32.

```python
import struct, zlib
import numpy as np

def encode_loken(rows: np.ndarray) -> bytes:  # float32 or float16, shape (rows, width)
    code = {np.dtype("<f4"): 0, np.dtype("<f2"): 1}[rows.dtype.newbyteorder("<")]
    head = b"\x00\x00\xc0\xffLKEM" + struct.pack("<HBBIII", 1, code, 0, *rows.shape, 0)
    body = head + np.ascontiguousarray(rows, rows.dtype.newbyteorder("<")).tobytes()
    return body + struct.pack("<I", zlib.crc32(body))
```

bfloat16 is the top half of each float32: `(rows.astype("<f4").view("<u4") >> 16).astype("<u2")` with code `2`.

#### torch.save

The payload is the archive `torch.save(tensor, buffer)` writes, base64-encoded.
The tensor has shape `(tokens, hidden_size)` or `(1, tokens, hidden_size)`, any strides and storage offset, on any device.

The server reads it without running the pickle.
It accepts only the opcodes, the globals and the persistent references of 1 plain tensor.
The accepted globals are `torch._utils._rebuild_tensor_v2`, `collections.OrderedDict`, `torch.FloatStorage`, `HalfStorage`, `BFloat16Storage` and `DoubleStorage`.

Every entry used is checked against its CRC-32.  
Anything else is refused: compressed or big-endian archives, torch's legacy format, sparse and quantized tensors, and tensors carrying attributes or hooks.

### Classification heads

A classification head is read from the checkpoint when the model loads.
It runs on the final hidden states of the loaded model.

| Checkpoint | Head tensors | Labels | Positions read |
|---|---|---|---|
| GGUF | `cls` followed by tanh, then `cls.output`, either one alone | `{architecture}.classifier.output_labels` | `{architecture}.pooling_type`: the mean for 1, the first token for 2, the last token otherwise |
| safetensors | `score` or `classifier` | `id2label` of `config.json` | the last token |
| BERT encoder, safetensors | `pooler.dense` followed by tanh, then `classifier` | `id2label` of `config.json` | the first token |

A label without a name is called `LABEL_0`, `LABEL_1` and so on.

The `problem_type` of `config.json` turns the logits into the scores of `probs` and `/score`, as vLLM does:

| `problem_type` | Scores |
|---|---|
| `regression` | the logits |
| `multi_label_classification` | the sigmoid of each logit |
| `single_label_classification`, or none | the softmax of the logits, the sigmoid of a single logit |

A BERT encoder checkpoint is claimed by its tensors and its `tokenizer.json`.
Its layers attend over the whole input and are placed through `HeteroPlan` and the ladder.
It answers the classify, score and pooling routes and writes no tokens.
A `{base}ForSequenceClassification` checkpoint loads as `{base}ForCausalLM` with its head.

A pair is written in the GGUF template `tokenizer.chat_template.rerank` when the file has one, with `{query}` and `{document}` replaced.
Without it the tokenizer encodes the 2 texts as a pair.

### Multi-vector models

A multi-vector model gives one vector per token.
It scores a query against a document by late interaction: each query vector takes its largest dot product with a document vector, and the score sums them.

The checkpoint's files make a model multi-vector:

| Checkpoint | Multi-vector when | Projection |
|---|---|---|
| GGUF | `{architecture}.pooling_type` is 0, or is absent and the file holds `dense_2` | `dense_2`, then `dense_3`, as llama.cpp converts them |
| sentence-transformers directory | `modules.json` lists a `Dense` module and no `Pooling` module, as PyLate saves a ColBERT model | the `linear` layer of each `Dense` folder, with an identity or tanh activation |
| safetensors | the weights hold a top-level `linear` or `colbert_linear` (ColBERT), or `custom_text_proj` or `embedding_proj_layer` (ColPali) | that layer |

Each token's final hidden state goes through the projection and is then L2-normalised.
A projection that does not read the model's hidden size is not served, and the model loads as a plain one.
The `query_prefix` and `document_prefix` of `config_sentence_transformers.json` go before a text query and a text document on the rerank and score routes, as PyLate reads them.

| Route | Answer of a multi-vector model |
|---|---|
| `POST /v1/embeddings` | `data[].embedding` is `[[...], ...]`, 1 vector per token. `usage` counts the vectors. `encoding_format` is `float` only. `dimensions` is refused. |
| `POST /pooling` with `token_embed`, `POST /v1/multi-vector` | the same vectors |
| `POST /v1/rerank`, `POST /rerank`, `POST /score` | the late-interaction score of each pair |

A query or a document of the rerank and score routes is a string, or `{"content": [...]}` of `text` and `image_url` parts.
An embeddings item is a page image as a conversation with 1 `image_url` part.
`/pooling` takes the same conversations in `messages`, and `/v1/multi-vector` takes `{image: ...}` items.
The image is a base64 data URL or an http(s) URL from a host in `image_fetch_hosts`.

A page image needs a model whose vision tower splices images into its text, such as a Qwen3-VL GGUF with its `mmproj` file.
The image stands in the prompt as the tower's placeholder, with the parts joined by nothing.
It gives 1 vector per row the tower writes.
A model without such a tower answers 400.
`/v1/rerank` answers a document that holds an image as `{"multi_modal": [...]}`, its parts.

The shapes follow vLLM 0.33's pooling API: the token embedding answer of `/v1/embeddings`, the `{"content": [...]}` score input and the rerank document.
The checkpoint conventions follow llama.cpp's GGUF conversion, PyLate's sentence-transformers modules, ColBERT's `linear` projection and ColPali's `custom_text_proj`.

### Pooling by kind of model

The classify, score and pooling routes answer what the loaded model can give.
A route the model cannot serve answers 400 with the reason, in vLLM's error shape: `{"error": {"message", "type": "BadRequestError", "param": null, "code": 400}}`.
The same shape carries the 404 of a model that is not found.

| Model | `/classify`, `classify` and `token_classify` | `/score` | `embed` | `token_embed` |
|---|---|---|---|---|
| Language model without a head, GGUF or safetensors | 400, no head | cosine when it declares a pooling type, else `yes` against `no` when its vocabulary has both, else 400 | the last token's state | 1 vector per token |
| Embedding model | 400, no head | cosine of the 2 embeddings | the pooled vector | 1 vector per token |
| Model with a classification head | the head's classes | 1 label: the score of the logit, the pair read together. Several labels: 400 | the last token's state | 1 vector per token |
| BERT encoder with a classification head | the head's classes | 1 label: the score of the logit, the pair read together. Several labels: 400 | the last token's state | 1 vector per token |
| Generative reranker | 400, no head | `yes` against `no` | the last token's state | 1 vector per token |
| [Multi-vector model](#multi-vector-models) | 400, no head | late interaction, for texts and page images | 1 vector per token | 1 vector per token |
| Text-image pair (CLIP, SigLIP) | 400, no head | cosine of the texts | the text vector, or the image vector for an image | 400 |
| Language model with a vision tower | as its language model | as its language model | as its language model | as its language model |
| Model split over a pipeline of nodes | 400, no hidden states | `yes` against `no` when its vocabulary has both, else 400 | 400 | 400 |
| Encoder-decoder, speech, audio, image and other models placed whole | 400 | 400 | 400 | 400 |

A model that batches concurrent requests leaves its batch worker for these reads, as it does for a request only the serial path serves.
The read waits for the requests the worker serves to end, then runs on the serial path.

### Adapters per request

A request adds text adapters to the loaded base model with `adapters`, a list of `{"name": ..., "strength": ...}` objects.

| Route | Where the field is read |
|---|---|
| `/v1/chat/completions`, `/v1/completions` | at the top of the body |
| `/api/chat`, `/api/generate` | in `options` |

- `name` is a file of the adapter directory, `lora_dir`, without its `.safetensors` suffix. `GET /v1/loras` lists them.
- `strength` multiplies the adapter's own `alpha / r` scale. It is 1 when absent.
- A name given twice, or a strength that is not a finite number, answers 400.
- Several adapters in one request add up.
- A request without `adapters` runs on the base weights alone.

The base weights are loaded once.
Each adapter is read on the first request that names it.
It then stays resident beside the layers it corrects, on their devices.
The placement counts the bytes of every text adapter of the directory that fits the model, read from the files' headers.

An adapter is a PEFT file in safetensors.
It corrects the `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` and `down_proj` projections of the layers it names.
A layer that fuses q, k and v into 1 projection takes their 3 deltas on it.
A layer that fuses the gate and the up into 1 projection takes their 2 deltas on it.
An adapter that corrects no projection of the model is refused.
A layer on a Vulkan or OpenCL device takes the adapter on that device.
The device holds the adapter's pairs in F32 from the first request that names it.
Its kernels add each pair to the output of the projection it corrects.

A request with `adapters` decodes 1 token per step on the sequential path, 1 request at a time.
It is not batched with other requests.
Beam search with `adapters` answers 400.
The adapters `POST /api/layers/swap` attaches apply to every request of the model, and those of a request add to them.

### vLLM's extensions

`/v1/completions` and `/v1/chat/completions` read the fields vLLM's server adds to OpenAI's.

| Field | What it does |
|---|---|
| `repetition_penalty` | Multiplicative penalty, in (0, 4], on every token already in the prompt and the answer. Wins over `frequency_penalty` and `presence_penalty`. |
| `min_p` | Drops the tokens less probable than this share of the most probable one. |
| `allowed_token_ids` | The only tokens that may be drawn. |
| `bad_words` | Words never written. The last token of each is banned after the tokens before it, at the start of a text and after a space. |
| `min_tokens` | Tokens written before an end token, a stop token or a stop sequence may end the answer. |
| `thinking_token_budget` | Tokens the reasoning may take on a chat completion, streamed or whole. The server then closes the reasoning with `</think>` and writes the answer. |
| `ignore_eos` | The model's end tokens and default stop sequences end nothing. The answer runs to `max_tokens`. |
| `stop_token_ids` | Tokens that end the answer besides the model's own. |
| `include_stop_str_in_output` | Keeps the stop sequence the answer ended on in the text. |
| `skip_special_tokens` | `false` keeps the special tokens drawn in the text. |
| `truncate_prompt_tokens`, `truncation_side` | Reads only this many prompt tokens: the last ones (`left`, the default) or the first ones (`right`). `-1` is the model's window. |
| `return_tokens_as_token_ids` | Writes each log-probability token as `token_id:<id>`. |
| `structured_outputs` | 1 constraint: `json` (a schema, as an object or a string), `regex`, `choice` (a list of strings), `grammar` (Lark, or llama.cpp's GBNF) or `json_object`. A JSON constraint also takes `disable_any_whitespace`, `disable_additional_properties` and `whitespace_pattern`. `guided_json`, `guided_regex`, `guided_choice`, `guided_grammar` and `guided_whitespace_pattern` are read the same way. `structural_tag` answers 400. |
| `cache_salt` | The request reuses no cached prompt prefix and leaves none for another. |
| `use_beam_search`, `length_penalty`, `early_stopping` | Answers the `n` best beams of a beam search of width `n`, best first. See [Beam search](#beam-search). |
| `echo` (chat) | Writes the final assistant message in front of the answer. |
| `add_generation_prompt` (chat) | `false` renders the conversation without opening the assistant's turn, with a Jinja template. |
| `continue_final_message` (chat) | The answer continues the final assistant message instead of opening a new turn. |
| `chat_template_kwargs`, `documents` (chat) | Variables handed to the model's template. `enable_thinking` is also the thinking preference. |
| `include_reasoning` (chat) | `false` leaves the reasoning out of the answer. |

These fields decode 1 token per step, without prompt-lookup drafts, captured graphs or prefix reuse:

- `min_p`
- `allowed_token_ids`
- `bad_words`
- `min_tokens`
- `skip_special_tokens: false`
- `cache_salt`
- a structured output
- `adapters`, described in [Adapters per request](#adapters-per-request)

These answer 400: `prompt_logprobs`, a request `chat_template`, and `continue_final_message` with `add_generation_prompt: true`.

These are accepted without effect: `priority`, `request_id`, `spaces_between_special_tokens`, `add_special_tokens`, `stream_interval` and the disaggregation fields.

#### Beam search

`use_beam_search: true` scores and stops as transformers' `generate(num_beams=n, length_penalty=..., early_stopping=...)` does:

- Each step ranks every continuation of the running beams by cumulative log-probability, read from the raw logits.
- Of the first `n`, those ending on an end token finish, and on the last step all of them finish.
  The others keep running.
- A finished beam scores its cumulative log-probability over its generated length, the end token counted, raised to `length_penalty` (default 1).
- `early_stopping: false` (default) stops once `n` beams are finished and the best running one cannot beat the worst of them at its current length.
- `early_stopping: true` stops once `n` are finished.
- `early_stopping: "never"` scores the running beam at `max_tokens` when `length_penalty` is positive.
- Ties rank the earlier beam first, then the lower token id.

The choices are the beams, best first.  
The text leaves out the end token.
`logprobs` carry every generated token, the end token included, so they sum to the beam's cumulative log-probability.

The model's end tokens and `stop_token_ids` end a beam.
`ignore_eos` runs every beam to `max_tokens`.  
Temperature, sampling knobs, penalties, stop sequences and token rules are not read.

A beam search request answers 400 with `stream`, `prompt_embeds`, `best_of` above `n`, a structured output and a required tool call.

A model whose KV cache cannot be cut back to a shorter sequence answers 500.
That covers a recurrent or sliding-window layer, and a backend other than the generic transformer.

vLLM's own beam search divides by the prompt and generated length without the end token.  
It finishes every end token among a beam's best `2n` candidates.
It always runs to `max_tokens`.

### Files and batches

| Route | What it does |
|---|---|
| `POST /v1/files`, `GET /v1/files` | Upload and list. `GET`, `DELETE /v1/files/{id}` and `GET /v1/files/{id}/content` read 1 file. |
| `POST /v1/batches`, `GET /v1/batches` | Run a JSONL of requests through the handlers a client would call, with answers written to an output file. `GET /v1/batches/{id}` and `POST /v1/batches/{id}/cancel` follow 1 batch. |

### Media

A route in the Feature column exists when its Cargo feature is compiled.

| Route | Feature | What it does |
|---|---|---|
| `POST /v1/audio/transcriptions`, `POST /v1/audio/translations` | `audio` | Speech to text. See [Transcription requests](#transcription-requests) for the formats and the times of segments and words. |
| `POST /v1/audio/speech` | `audio` | Text to speech. `response_format` is `wav` (default), `pcm`, `mp3`, `flac`, `opus` (Ogg) or `aac` (ADTS). Another name answers 400 with the list. `GET /v1/audio/voices` lists the voices. See [Speech requests](#speech-requests) for the formats, the stream and the fields each kind of checkpoint takes. |
| `POST /v1/audio/separate` | `audio` | Split a mix into stems. |
| `GET /v1/audio/voices` | `audio` | The `voice` presets in `data`, and the stored voices as Voice objects in `custom_voices`, oldest first. `data` also lists the speakers of each checkpoint of the store that names its voices. Such an entry has the speaker's name as `voice`, the checkpoint's id as `family` and `model`, its dialect as `accent` or `null`, `gender` `null` and `is_default` false. |
| `POST /v1/audio/voices` | `audio` | Create a voice and keep it. The answer is a Voice object: `id`, `created_at`, `name`, `object` `audio.voice`, `type` and `prompt` for a voice from a description. `type` `prompt` takes a JSON body or a multipart form with `name` (1 to 256 characters), `prompt` (1 to 2000) and `script_hint` (1 to 2000). The voice design checkpoint speaks `script_hint` once in the voice `prompt` describes. `script_hint` is a sentence in the language the voice will speak. A request without it answers 400. The speaker encoder of a checkpoint that clones then turns that speech into the stored voice. `type` `audio_sample`, the default, takes a multipart form with `name`, `audio_sample` (an audio file of at most 10 MiB and 60 s) and `consent`, the id of a consent recording. An unknown consent answers 404. `model` names either checkpoint. Absent or `auto`, each comes from the store. |
| `GET /v1/audio/voices/{id}`, `DELETE /v1/audio/voices/{id}` | `audio` | Read or delete 1 stored voice. Deleting keeps its consent. An unknown id answers 404. |
| `POST /v1/audio/voice_consents`, `GET /v1/audio/voice_consents` | `audio` | Keep a consent recording: a multipart form with `name`, `language` (a BCP 47 tag) and `recording` (an audio file of at most 10 MiB and 60 s). The answer is a VoiceConsent object: `id`, `created_at`, `language`, `name` and `object` `audio.voice_consent`. The list takes `after` and `limit` (1 to 100, 20 by default) and answers `data`, `has_more`, `first_id` and `last_id`. loken does not check that the recording speaks a consent phrase. loken cannot check that the person of the recording is the person of a sample. |
| `GET`, `POST`, `DELETE /v1/audio/voice_consents/{id}` | `audio` | Read, rename by a JSON `name`, or delete 1 consent and its recording. An unknown id answers 404. |
| `POST /v1/audio/generations` | `audio` | Music and sound effects from a description. `response_format` is `wav` (default), `mp3`, `flac`, `opus` or `aac`, another name answers 400. A MIDI model answers a `.mid` file at tempo `bpm`, from 20 to 300 and 120 when absent. A tempo out of range answers 400. |
| `POST /conversation` | `audio` | 1 turn of a conversation, routed by what the prompt asks for: chat, vision on an attached image, image generation, speech or sound. Rules decide the clear cases and a small classifier model the rest. The reply carries `route`, `routed_by` and the picture or clip beside the message. `stream` sends events, `model` is the chat model to prefer, `image_model` and `tts_model` name the renderers. |
| `POST /voice` | `audio` | Speech in, speech out: transcription, a chat turn, then the reply spoken. |
| `POST /v1/images/generations`, `POST /v1/images/edits`, `POST /v1/images/variations` | `image` | Image generation. `edits` and `variations` take a multipart form with `image` (PNG or JPEG), `prompt` (not for `variations`), `model`, `n`, `size`, `response_format` and the extension fields `strength` and `seed`. `response_format` is `url` by default: the picture is stored as a file and answered as a URL built on `public_url`, or on the request's `Host`. `b64_json` returns the picture inline. Any other value answers 400. |
| `GET /v1/loras` | `image` | The adapters of the adapter directory, by name: image adapters and the text adapters of [Adapters per request](#adapters-per-request). |
| `POST /v1/video/generations` | `video` | Text- and image-conditioned clips. |
| `POST /api/video/plan` | `video` | What a clip of a given length will cost, before rendering it. |
| `GET /v1/renders`, `POST /v1/renders/{id}/cancel` | none | Renders in flight of the calling key, and cancelling 1. See [Naming a render](#naming-a-render). |

### Transcription requests

`response_format` is `json` (default), `text`, `verbose_json`, `srt` or `vtt`.
Another name answers 400 with the list.

| Field or format | What it gives |
|---|---|
| `json` | `text` alone. |
| `text` | The transcript as plain text. |
| `verbose_json` | `task`, `language`, `duration`, `text` and `segments`. |
| `srt`, `vtt` | 1 cue per segment, at the segment's times. |
| `timestamp_granularities[]` `segment` | Each segment of `verbose_json` carries `start` and `end` in seconds from the timestamps the model emits. |
| `timestamp_granularities[]` `word` | `verbose_json` also carries `words`, 1 object per word in order, with `word`, `start` and `end` in seconds. |

Without `timestamp_granularities[]`, `verbose_json` carries 1 segment that spans the whole recording.
`srt` and `vtt` always carry the segment times.
`word` is read with `verbose_json` alone, as OpenAI does.

The times of the words come from the checkpoint:

- A checkpoint whose `generation_config.json` lists `alignment_heads` times its words through the cross attention of those heads. The decoder reads each window's transcript again, and dynamic time warping over the attention of those heads gives the start of each token.
- Any other checkpoint shares the span of each segment among its words, in proportion to their tokens.

A word opens at a token that starts with white space.
A transcript without white space, such as Japanese or Chinese, gives 1 word per run of tokens that decodes to whole characters.
A model that takes the clip in its prompt answers no `words`.

A recording longer than 1 encoder window is read in windows.
The window length is the encoder's input, read from the checkpoint's `config.json`, which is 30 s for Whisper.
A window that does not reach the end of the recording ends inside a silence:

- The level of a frame is the mean of its log mel bands.
- The silence level is the split of the recording's own levels into a quiet class and a loud class that maximises the variance between them.
- The window ends at the middle of the silent run whose length, times the audio the window keeps up to it, is the largest.
- A window without a silent run after the speech it opens on keeps its full length.

The texts, the segments and the words of the windows are joined in order, with their times counted from the start of the recording.

### Speech requests

Every speech engine answers every format, at the rate and channel count it produces.

| `response_format` | With `stream` |
|---|---|
| `wav` (default) | A header, then the samples |
| `pcm` | The samples |
| `mp3` | 1 complete stream per sentence, in order |
| `opus` (Ogg) | 1 complete stream per sentence, in order |
| `aac` (ADTS) | 1 complete stream per sentence, in order |
| `flac` | Not streamed. The request answers 400 |

- `opus` takes 8, 12, 16, 24 and 48 kHz. Another rate is resampled to 48 kHz.
- `aac` takes the ADTS rates. Another rate is resampled to 48 kHz.
- The bit rate is the encoder's own default for speech.
- `stream` sends each sentence as it is spoken.
- `stream_format` `sse` answers every format as a base64 clip in its `done` event.

#### How the text is read

Every speech model reads `input` through 1 preparation step, before its own tokens or phonemes.

| In the text | Read as |
|---|---|
| A word of 2 capitals or more, with more capitals than small letters: `KV`, `MoE`, `RTX4090` | Its letters, a run of digits kept as 1 number: `K V`, `M O E`, `R T X 4090` |
| Capitals with a final `s`: `GPUs` | Its letters, then `'s`: `G P U's` |
| A camel-case part of 2 capitals or more: `OpenAI`, `macOS` | That part spelt: `Open A I`, `mac O S` |
| `<phoneme alphabet="ipa" ph="lˈoʊkən">loken</phoneme>` | The IPA of `ph`. `alphabet` defaults to `ipa`. `x-arpabet` is converted to IPA |
| The inline form of misaki, the word in brackets then the IPA between slashes in parentheses | The IPA between the slashes |
| `<sub alias="kilobyte">KB</sub>` | The alias, as written |
| `<say-as interpret-as="characters">abc</say-as>`, or `spell-out` | Its letters |
| A word of the lexicon | Its entry |
| A `<speak>` document | Its text and the elements above. A `break` becomes a space. Any other element is read as its content |

- The inline syntax is the `phoneme`, `sub` and `say-as` elements of SSML 1.1.
- The 2 forms of a pronunciation:

```text
Say <phoneme alphabet="ipa" ph="lˈoʊkən">loken</phoneme> or [loken](/lˈoʊkən/).
```

- A model that takes phonemes, such as a Piper voice, takes the IPA as written.
- A style-vector model takes the IPA in misaki's symbols: `oʊ` becomes `O`, `eɪ` becomes `A`. A pronunciation already written in misaki's symbols is kept.
- A model that reads text takes an English respelling of the IPA: `lˈoʊkən` is read as `lohkuhn`.
- A word written in capitals is spelt. Write it in small letters, or give it a lexicon entry, to have it read as a word.
- A markup that does not parse is read as text.

The lexicon:

- The built-in English lexicon is [`speech_lexicon.tsv`](../src/inference/media/speech_lexicon.tsv), carried by the binary.
- A line is `TERM<TAB>say<TAB>TEXT` or `TERM<TAB>ipa<TAB>IPA`.
- The files `speech_lexicons` names in the [configuration](CONFIGURATION.md) are read on top of it, in PLS, this format or CMUdict.
- A later file wins over an earlier one and over the built-in entries.
- A term matches its own spelling, and that spelling with a capital first letter.
- A term written in capitals alone matches the word in any case.

#### pocket-tts

- It speaks a long text in the chunks its reference generates apart: its sentences grouped up to the reference's chunk of tokens, a longer sentence cut at its clauses.
- Its `stream` sends each chunk as it is spoken.

#### A checkpoint whose voice is described in words

| Field | Effect |
|---|---|
| `voice_description` | The timbre. Absent, the timbre is the description of the `voice` preset |
| `instructions` | The style. With `voice_description`, the timbre comes first |
| `language` | A BCP-47 code or a name its configuration lists. Absent or `auto`, the model picks the language. Another language answers 400 with the list the checkpoint speaks |
| `seed` | Absent, the draw derives from a hash of the timbre, so the same request gives the same audio |
| `temperature`, `top_p`, `max_steps` | Replace the values of its `generation_config.json` |

A whole answer:

- It speaks a whole text in 1 call.
- It splits the text at paragraphs then sentences only when 1 call cannot hold the speech.
- A clip is drawn again once with the next seed when its frames per text token exceed both of 2 bounds: a fixed pace, and a multiple of the median the loaded checkpoint measured for texts of its language from half to twice its length.
- The shorter draw is kept when both run long.
- The 2 bounds are `TOKEN_PACE` and `MEDIAN_FACTOR` in `src/inference/model/qwen3_tts/overrun.rs`.
- A request with `seed` is drawn again the same way.

A streamed answer:

- Its audio leaves while it draws the frames: each piece the decoder gives leaves at once.
- `wav` and `pcm` leave as 1 continuous stream. `mp3`, `opus` and `aac` leave as 1 complete stream per piece.
- The text is spoken in 1 call when the talker's cache holds its prompt and the checkpoint's frame limit.
- Otherwise it is spoken a part per call, its paragraphs else its sentences, each with the same seed.
- A call that reaches the checkpoint's frame limit ends the stream there.
- A streamed clip is never drawn again.

#### A speech talker that clones

It speaks a stored voice only.

| Request | Answer |
|---|---|
| `voice` names the id of a stored voice, as a string or as an object with an `id` | The voice is spoken. Without `model`, the checkpoint that made it speaks it |
| A checkpoint whose speaker embedding has another width | 400 |
| A stored voice with `voice_description` or `instructions` | 400 |
| An id the store does not hold | 404 |
| No stored voice | 400 with how to create one |

Without `seed` the draw derives from a hash of the voice id.

#### A speech talker that names its voices

It speaks the voice `voice` names, matched without case, in the style `instructions` gives.

| Request | Answer |
|---|---|
| No `voice`, or a name its configuration does not list | 400 with the names it lists |
| A `voice` that a checkpoint of the store names, sent without that checkpoint as `model` | 400 with the checkpoint to name |
| A `model` that adds a voice after the id of a speech talker | 400 with the field its checkpoint takes the voice from |
| `voice_description` | 400: a voice described in words is spoken by the VoiceDesign variant |
| A stored voice | 400 with the checkpoint that made it |

- A dialect speaker speaks its dialect when `language` is absent, `auto` or Chinese, and another language when `language` names it.
- Without `seed` the draw derives from a hash of the voice name and the style.

### Stored voices

The voices and the consents live in a `voices` directory beside the Hugging Face store: the parent of `huggingface_models_dir` when it names a `hub` directory, else that directory.
When the key lists several directories, the first one holds them.

| Entry | Directory | Files |
|---|---|---|
| Voice | `voices/voice_<32 hex digits>/` | `voice.json` with the id, the name, the creation time, the type, the description or the consent, the checkpoint that made the embedding and its width. `speaker.safetensors` with the speaker embedding. |
| Consent | `voices/cons_<32 hex digits>/` | `consent.json` with the id, the name, the language and the creation time. The recording as uploaded. |

An entry is written under a staging name and renamed into place. The audio sample of a voice is not kept.

### Naming a render

A render takes the `X-Request-Id` of its request as its identifier.
The server answers with the same header on every response.
Without a valid header the server gives the render an identifier of its own.
A valid identifier has letters, digits, dot, underscore and dash, 64 characters at most.

- A client that sends its own identifier stops the render with `POST /v1/renders/{id}/cancel`.
- Reusing an identifier of the same key while its render runs cancels that render.
- 2 keys can use the same identifier. Each reaches its own render.
- These renders register: image generation, image edit and variation, music, sound effect, MIDI, transcription, separation, video and speech.

### Requests that share a pass

| Route | Grouped when | Shared pass |
|---|---|---|
| `POST /v1/audio/transcriptions`, `/translations` (Whisper) | the same resident model | The window of every clip of 30 s or less runs through the encoder as 1 batch. Each clip decodes on its own window. A longer clip is read as the model's reference transcription reads it. Each window decodes with timestamps, and the next window starts where the last segment the model left unfinished starts. A window that does not reach the end of the clip ends inside a silence. That clip encodes each window when its decode reaches it. |
| `POST /v1/images/generations` (an SDXL checkpoint) | not streamed, `n` 1, no `control_image`, no `regions`, and the same model, `size`, step count, `sampler`, `scheduler` and `loras` | The group takes the media gate once. Its renders denoise as 1 batch, with the prompt, `negative_prompt`, `guidance` and `seed` of each request. |

A request starts at once when no group of its kind runs, and queues behind the group otherwise:

```mermaid
sequenceDiagram
  participant R1 as Request 1
  participant R2 as Request 2
  participant R3 as Request 3
  participant G as Group of its kind
  R1->>G: No group running, starts at once
  R2->>G: Arrives while it runs, queues
  R3->>G: Arrives while it runs, queues
  G-->>R1: Answer
  Note over G: Queue runs<br/>as the next group
  G-->>R2: Answer
  G-->>R3: Answer
```

A group holds as many requests as the roomiest card has free memory for, 1 request's scratch each.
The rest of the queue waits for the group after.  
With no card, a group holds every queued request.

Each request keeps its own seed and no row of a batch reads another row.
A request answers what it answers alone, up to the rounding of a larger matrix product on a card.

A request that fails on its own, such as a clip the server cannot read, fails alone and its companions answer.
An image batch that fails as a whole renders each request alone.

A streamed render on any of these routes sends events with `status`, `phase`, `phase_label`, `step`, `total` and `elapsed_ms`.
Every event carries `node`, the name of the node that renders, or null when the server runs alone.

### Media input limits

Every chat route caps the images per request, the pixels per image and the seconds of audio.
The chat routes are `/api/chat`, `/api/generate`, `/v1/chat/completions`, `/v1/responses` and `/v1/messages`.

The caps are built in and follow the decoder's allocation budget.
No key sets them.
A request past 1 of them is answered 400 naming the cap and the value it carried, before the image is decoded.
`image_fetch_hosts`, under `[inference]`, names the hosts an image given by URL is fetched from, see [CONFIGURATION.md](CONFIGURATION.md#media-input).

## Messages API surface

| Route | What it does |
|---|---|
| `POST /v1/messages` | Messages. Takes content blocks and images, `tools`, `tool_choice`, `disable_parallel_tool_use`, `thinking` (its `budget_tokens` closes the reasoning once spent), `output_format`, `top_k`, `seed`, `stop_sequences`. `max_tokens` is required. Returns a thinking block before the text, `stop_reason` with the sequence matched, and cache counts and the [`loken` object](#per-request-figures) in `usage`. Streams as the official event stream, with `error` events. |
| `POST /v1/messages/count_tokens` | Count the prompt with the model's own tokenizer. |
| `POST /v1/messages/batches`, `GET /v1/messages/batches`, `GET /v1/messages/batches/{id}` | Batches in the Messages API's shape. |
| `POST /v1/messages/batches/{id}/cancel`, `GET /v1/messages/batches/{id}/results` | Stop 1 batch, and serve its JSONL. |

A 401, 429 or 404 under `/v1/messages` carries the Messages API envelope.
The request id comes back in the `request-id` header.

An image block with a URL source, `{"type": "image", "source": {"type": "url", "url": ...}}`, is fetched from a host in `image_fetch_hosts` and held to the media caps.
A host outside the list is answered 400 naming the host.

A part the server cannot take, such as a document block, is refused with the reason.

## How a request ends

- An answer ends on any of the model's end tokens, with `done_reason` `stop` and the token left out of the text.
  The end tokens are those the files declare:
  - the end-of-sequence id, and every id of `tokenizer.ggml.eos_token_ids` or of the `eos_token_id` list of `generation_config.json`
  - the ids of `tokenizer.ggml.eot_token_id`, `tokenizer.ggml.eom_token_id` and the FIM pad, repeat and separator keys
  - the padding token, when the vocabulary marks it as a control token
  - the control token the chat template writes right after the content of an assistant turn that ends a conversation
  - a stop sequence of the model's parameters that is the whole text of a control token
- The stop sequence an answer ends on is left out of the text.
  `include_stop_str_in_output` keeps it on the OpenAI routes.
- `logprobs` carry 1 entry per token written, in a streamed answer and in a whole one.
  The token that ended the answer is not 1.
  A stream's last entries may come with its final chunk.
  A request that asks for them is served by the serial path, which draws them.
  One that arrives while the batch worker serves other requests waits for them to end.
- A generation that fails while streaming ends an OpenAI stream with a `{"error": ...}` frame and no finish chunk.
  The Responses route turns that frame into a `response.failed` event.
- A Responses stream whose source ends without its final marker ends as `response.incomplete`.
- A request refused by the rate limit carries `Retry-After`: the seconds until the client has a token again.
  A client whose allowance never refills gets none.
- Each loaded language model has its own inference slots, 1 per copy, so 2 models serve requests at once.
- A request that waited for an inference slot and got `503` carries `Retry-After` once a request has ended. It counts the requests ahead and the request itself, each holding a slot for the mean time slots were held, over the slots that run at once.
  When the model's running requests have an expected end, `Retry-After` is that end, never less than the count above.
- A request with too many messages, an unknown role or too many characters in all is refused with a 400.
  The Messages route applies the same bounds.

## Whose cached prompt it is

A cached prompt belongs to the API key that wrote it.
Another key never finds it, so the time to a first token and the count of cached tokens tell a caller nothing about what others sent.

- Covered: the prompt held in memory, the saved copies of the KV cache, the KV and decode-state caches on disk, and `POST /api/cluster/prefix`.
- Covered: the prompt blocks the batch worker shares between requests, and the earlier answers a request drafts from.
- Covered: the renders in flight. `GET /v1/renders` lists those of the calling key, and `POST /v1/renders/{id}/cancel` stops only those.
- Covered: a stored Responses object. Only its key reads it, continues it with `previous_response_id` or deletes it.
- With `require_auth` off, or with no distinct key, every caller shares a scope and cached prompts are shared as before.
- `cache_salt` still keeps a request out of the cache. It is not needed to keep keys apart.
- Covered: uploaded files and batches. Only the key that made them lists, reads, deletes or cancels them.

## Per-request figures

`prompt_tokens`, `input_tokens` and `prompt_eval_count` count the context rows an image, a video frame or a clip takes, as well as the prompt's tokens.

The prompt counts of an answer:

| Field | Routes | Holds |
|---|---|---|
| `prompt_eval_count` | `/api/generate`, `/api/chat` | Every prompt position, read or served from the cache. |
| `prompt_eval_cached_count` | `/api/generate`, `/api/chat` | The prompt positions served from the cache. |
| `usage.prompt_tokens` | `/v1/chat/completions`, `/v1/completions` | Every prompt position, read or served from the cache. |
| `usage.prompt_tokens_details.cached_tokens` | `/v1/chat/completions`, `/v1/completions` | The prompt positions served from the cache. |
| `usage.input_tokens` | `/v1/responses` | Every prompt position, read or served from the cache. |
| `usage.input_tokens_details.cached_tokens` | `/v1/responses` | The prompt positions served from the cache. |
| `usage.input_tokens` | `/v1/messages` | The prompt positions read. |
| `usage.cache_read_input_tokens` | `/v1/messages` | The prompt positions served from the cache. |

A whole answer and a streamed one report the same counts when the cache serves them the same positions.
A prompt sent again as it was can be served whole from the cache.
Its cached count is then the whole prompt, and no position is read.

A chat answer on `/v1/chat/completions` and `/v1/messages` reports its own figures in a `loken` object inside its final usage:

| Route | Where |
|---|---|
| `/v1/chat/completions` | `usage` of a whole answer. The usage chunk of a stream, sent when `stream_options.include_usage` is set. |
| `/v1/messages` | `usage` of a whole answer. `usage` of the `message_delta` event of a stream. |

```json
"loken": {
  "queue_ms": 1.2, "prefill_ms": 840.5, "decode_ms": 2210.0,
  "energy": {"joules": 95.3, "gpu_joules": 80.1, "cpu_joules": 15.2, "estimated": false, "share": "work"},
  "kv": {"used_tokens": 1830, "capacity_tokens": 32768}
}
```

| Field | Meaning |
|---|---|
| `queue_ms` | From the request's arrival at the model to the start of its prompt. |
| `prefill_ms` | Reading the prompt, to the first token. |
| `decode_ms` | Writing the answer after the first token. |
| `energy.joules` | The domains read, summed. |
| `energy.gpu_joules` | From the GPU energy counter. Absent when no counter is read. |
| `energy.cpu_joules` | CPU package and DRAM. Read from RAPL. `null` when RAPL is not readable. |
| `energy.estimated` | `true` when the CPU part is not read from RAPL. |
| `energy.share` | `alone` when no other request was active during the request, `work` when others were. |
| `kv.used_tokens` | The request's sequence in the KV cache when it ended. |
| `kv.capacity_tokens` | The tokens the cache of the loaded model holds. |

The energy meter is read at every start and end of a request.
Each reading between 2 of them is split among the requests active over it, by the tokens each computed over it (prompt read and answer generated).

A reading over which no request computed a token is split evenly.  
A request's energy is the sum of its parts.

A request that arrives while another reads the meter does not wait for it.
The energy drawn meanwhile goes to the next reading, so a request's figure can miss a few milliseconds of draw.

A field loken does not measure is left out.  
`energy` is absent when no domain is read.  
`kv` is absent when the backend does not report its cache.
A request served by the batch worker reports its sequence in the worker's paged pool, and the tokens of that pool.

An answer that gathers several generations (`n` above 1) reports the sum of their figures.
Times and energy are added, `share` is `work` when any generation shared its energy, and `kv` is the place after the last generation.
A beam search reports 1 set of figures for the whole search, and `decode_ms` covers every beam.

`completion_tokens_details.accepted_prediction_tokens` counts the drafted tokens the model kept, and `rejected_prediction_tokens` the ones it refused.
Both stay at 0 for a request served by the batch worker, which does not draft.
A lone request takes the serial path when its measured rate is the higher, and reports its drafts there.
A request that serial decode began and the worker finished reports its whole answer and the drafts of its serial part.

A streamed answer whose prompt is still being read after 250 ms reports the reading as an SSE comment line, about every 250 ms until the first token, on both routes:

```
: loken-prefill {"done": 2048, "total": 8192}
```

`done` is the prompt tokens read so far and `total` the tokens to read, the cached prefix left out.
The serial path and the paged batch worker read a long prompt a prefill chunk at a time, and `done` moves at each chunk.
The batch worker of a model that keeps a state per sequence reads a prompt in the forwards its model cuts it into, and `done` moves at each forward.
Inside a forward over prompt rows, `done` moves with each layer of the model: it adds the share of the forward's rows that the layers done stand for.
A prompt the prefill peer reads reports the peer's reading of the whole prompt until the peer hands it over, then the rest read here.
A peer of an earlier version reports nothing while it reads, and `done` stays at 0 until its hand-over.

A prompt read in under 250 ms sends no comment line.

A tool call is sent whole once it ends, as the `tool_calls` of a chunk.
While the model writes it, the chat completions route sends its text as it grows in SSE comment lines, the text as a JSON string:

```
: loken-held "<tool_call>\n<function=read_file>\n"
```

A client may read that text for loops.
A call whose text repeats itself ends the answer: the generation stops, no call is sent, and the reason is `length`.

A client that follows the SSE specification ignores comment lines.

## Decisions

`POST /api/decide` answers typed questions about a block of state.
Each option of each question gets 1 probability.
A question's probabilities sum to 1.

```json
{
  "model": "<model>",
  "state": "Help! My payouts have been failing for 3 days!",
  "questions": [
    {"name": "team", "type": "choice", "question": "Which team should handle this?", "options": ["billing", "sales", "retail"]},
    {"name": "urgent", "type": "yes_no", "question": "Does this convey urgency?"},
    {"name": "mood", "type": "score", "question": "How frustrated is the writer?", "options": ["calm", "frustrated", "furious"]}
  ]
}
```

| Field | What it holds |
|---|---|
| `state` | The text the questions are about. Other JSON is written as indented text. |
| `questions[].type` | `choice` for 1 option of a list, `score` for 1 level of a scale listed lowest first, `yes_no` for `yes` or `no`. |
| `questions[].question` | What is asked. |
| `questions[].options` | The options of a `choice` or the levels of a `score`, at least 2, each listed once. A `yes_no` question takes none. |
| `questions[].name` | The name its answer carries back. Its index in the list by default. |

The answer lists the questions in the request's order:

| Field | What it holds |
|---|---|
| `answers[].options[]` | Each option in the request's order, with its `probability` and its `logprob`. |
| `answers[].answer` | The most probable option. |
| `answers[].expected_level` | For a `score`, the sum of each level's index times its probability, the lowest level counted 0. |
| `usage.prompt_tokens` | The rows the model read. |
| `usage.shared_tokens` | The tokens at the start of every question's prompt, read once. |

Each question is a prompt that begins with the state:

```
<state>
{state}
</state>
<question type="{type}">
{the line of the type}
{question}
<options>
1. {option}
2. {option}
</options>
</question>
<answer>
```

The line of the type is:

| Type | Line |
|---|---|
| `choice` | `Select exactly one option.` |
| `score` | `Rate the state against the ordered levels below (lowest first).` |
| `yes_no` | `Decide whether the statement is true of the state.` |

The tokens every prompt shares are read once.
Each question then reads its own tokens from there.

An option is the text that follows `<answer>`.
Its `logprob` is the sum of the log-probabilities of its tokens, each read after the prompt and the option's tokens before it.
An option of 1 token costs no read beyond its question's prompt.
An option of several tokens costs 1 forward of its tokens but the last.
The probabilities are the softmax of the options' `logprob`.
They are the model's own distribution over the options: no temperature is applied.

Between 2 questions, the model goes back to the state:

| Model | How it goes back |
|---|---|
| Its cache is its whole state | The rows past the state are cut. |
| It has recurrent states | The copy made after the state comes back, and the attention rows past the state are cut. |
| Any other, such as one with a sliding-window layer | The state is read again. |

The model goes back to the end of a question's prompt between 2 options of several tokens in the same way.

### A checkpoint with a decision head

A checkpoint directory may carry a decision head in place of the options' tokens.
The head is the safetensors file directly in the directory that holds `norm`, `q` and `k`, each a weight and a bias.
The route then answers every question with the head:

| Step | What the head does |
|---|---|
| Query | The hidden state after the final norm at the last token of the question's prompt, through the head's LayerNorm and `q`. |
| Key | The hidden state at the last token of each option's line, through the same LayerNorm and `k`. |
| Logit | The key's dot product with the query, over the square root of the width of `q`. |
| Temperature | The logits of a question are divided by the temperature of its type. |
| Probability | The softmax of the question's logits. |

The temperatures come from the checkpoint's JSON file that declares `temperature_by_kind`.
A type it leaves out takes its `temperature`, else 1.
Its `max_length` bounds the state and a question together.
`logprob` is then the logarithm of `probability`.

The prompt is the one the head was trained on:

| Part | How it is written |
|---|---|
| Types | `choice`, `score`, and `noul` for a `yes_no` question. |
| A `yes_no` question | The lines `false` and `true`, each followed by ` — ` and the description the reference gives it. `yes` stands for `true`. |
| A `score` | Each level under its index from 0, followed by ` — ` and the level's text. |
| A question without text | Its line stays, empty. |
| Tokens | The state's part encoded with the tokenizer's special tokens, each question's part encoded apart without them. |

A checkpoint directory may also carry a PEFT adapter: an `adapter_model.safetensors` beside its `adapter_config.json`, in the directory or in a directory inside it.
The adapter is attached at the load and stays attached whatever adapters a request selects.
Each pair is scaled by `lora_alpha / r` of its configuration.
It corrects the projections of attention, feed-forward and delta-rule layers.

The route writes over the model's cache.
The prompt a later request shares with an earlier one is then read again.

## Server, models and cluster

| Route | What it does |
|---|---|
| `GET /health` | `status`, `service`, `version`, `time`, `uptime_seconds`, `loaded_models` and `loaded` (count of language models, and whether image, audio and tts are warm). Exempt from authentication, as is `GET` or `POST /ping` (an empty 200, for SageMaker and vLLM clients). |
| `GET /version` | The server's version, in vLLM's shape. |
| `GET /load` | Requests running and queued, as vLLM's `server_load`. |
| `POST /reset_prefix_cache` | Every loaded language model drops its session records, its resident KV and the logits of its last prefill. The KV snapshots, the disk tier and the batch worker's prefix cache stay. |
| `GET /metrics` | OpenMetrics, with the `metrics` feature only. Reports uptime, resident models, gate depth, in-flight generations, decode rates, devices and energy totals. Per model, it reports histograms over requests of the wait at the gate, the wait for the model, the prompt's reading, the answer's writing, the prompt and answer tokens and the prompt tokens served from the cache. |
| `GET /api/models`, `GET /api/models/loaded` | The catalogue, and what is resident with its placement per device. Every family lists its layers by device. A text or image model is 1 entry. A voice, transcription, sound or separation model, and what the video pipeline stages on the host, is 1 entry per part, named `model (part)`. A render in progress is listed the same way, 1 entry per loaded part, with a `status` such as `rendering sound: codes 12/300`. Before its first part loads, the render is 1 entry with the status alone. The free memory published beside these is what the driver has, and a finished job's memory is returned to it when the job ends. |
| `POST /api/models/validate`, `POST /api/models/repair` | Check a model's files, and fetch what is missing. |
| `POST /api/models/plan` | Where a load of the language model named by `model` would put its layers, from the plan a load runs, without reading a weight. See [Placement preview](#placement-preview). |
| `POST /api/swap` | Replace the resident model. |
| `POST /api/calibrate` | Record the activations of a released checkpoint, named by its Hugging Face id, on the given `texts`, as the calibration `name`. `excerpt`, `tokens` and `rows` size the pass. Streams NDJSON unless `stream: false`. |
| `POST /api/convert` | Convert a released checkpoint into the model `name:tag`. A block-scaled checkpoint needs the calibration record named by `calibration`. Another checkpoint the generic route serves takes one when it is named. `complete` finishes an existing conversion instead. Streams NDJSON unless `stream: false`. |
| `POST /api/layers/swap` | Attach or detach adapters on a loaded model without reloading it. The body is the set the model should end up with. The adapters apply to every request. A request picks its own with [`adapters`](#adapters-per-request). |
| `POST /api/draft/attach`, `POST /api/draft/detach`, `GET /api/draft/status` | Speculative decoding for the resident model, after a tokenizer compatibility check. |
| `GET /api/inflight` | Requests in flight and queued, by priority. A completion with a `suffix` is an editor filling in the middle and goes first. The lines of the batch APIs yield the cards to whoever is waiting. The rest is interactive. |
| `GET /api/layer_perf`, `GET /api/stage_perf` | Where a decode step's time goes, per layer and per stage. Both record only while measurement is on. `?enable=1` on either switches it on and zeroes the counters, `?enable=0` switches it off, and each reply says whether it is on. It is off by default because it costs a device synchronisation per stage. A layer's figure is what issuing it costs the calling thread. A streamed decode also times each token's iteration and its parts (`token: prepare`, `token: launch`, `token: sample`, `token: stream`) under `offload_stages`. The batched decode of a wide-residual model times its stages there too: `mix_token`, `token mixer`, `output projection`, `combine`, `mix_ffn`, `experts`, `engram`, `exchange` and `head`. The parts of `experts` are `experts: router`, `experts: tier`, `experts: reads asked`, `experts: shared on the host`, `experts: host` and `experts: card wait`. The parts of a prompt's `token mixer` in a compressed band layer are `token mixer: front`, `token mixer: pool`, `token mixer: index keys`, `token mixer: index queries`, `token mixer: scores`, `token mixer: candidates`, `token mixer: top rows` and `token mixer: attend`. The host tier of a wide-residual model counts its decoded rows' misses by cause under `prediction` (`never_kept`, `left_at_prompt`, `left_at_decode`, `missed_ahead`) with the bytes not in memory when asked for (`absent_kept`, `absent_missed`, `absent_ahead`). Under the `fast` level, `replaced` counts the routed slots given to an expert outside the exact choice and `skipped` the slots left empty. The host tier also traces every forward of each layer under `host_tier_trace`. A read of the trace empties it. |
| `GET /api/distributed/devices` | The compute devices and their state. It lists every device a plan may give layers to, each with its `backend`: the cards of CUDA and ROCm, the Vulkan and OpenCL devices the allowed backends keep, and the host. |
| `GET /api/distributed/stats`, `GET /api/distributed/recommend` | What this node runs with, and the largest model in the catalogue that fits what is free. |
| `GET /api/multi-device/status` | How the resident model is spread across devices. |
| `GET /api/cluster/state`, `GET /api/cluster/peers` | What a node publishes about itself, and who it sees. |
| `POST /api/pipeline/tail` | Run this node as 1 segment of a pipeline: layers `from` to `to` of `model`, relaying to `next`. Answers the wire port the upstream connects to. The head calls it, not an operator. |
| `POST /api/cluster/measure` | Measure what a layer of `model` costs on this node and publish it. A head asks a peer with no cost for the model before it plans the cut of a dense model. |
| `POST /api/cluster/prefill` | Read a `prompt` for a peer serving the same model and answer its KV cache as `application/octet-stream`. A node that accepts `application/vnd.loken.prefill-stream` gets the reading as it goes, then the KV cache. |
| `POST /api/cluster/prefix` | How much of a prompt this node already holds in its KV. |

In a cluster with a secret, the calls between nodes carry a signature and are refused without it, see [Authentication](CLUSTER.md#authentication).

### Placement preview

`POST /api/models/plan` takes `{"model": "<name>"}` and answers the plan a load of that model would build now.
`name` is read when `model` is absent.
The name resolves as a load resolves it: a GGUF file or split set, an Ollama package, a safetensors checkpoint directory, or a repository already in the Hugging Face cache.
The plan comes from the function the load runs.
It holds the same offer of the cards, the same context choice, the same host plan for routed experts, the same cut by card speed and the same host tier of the cache.
The cards are read as they are, under the load admission.
A Vulkan or OpenCL device is offered only when its layers run the model, as the header says: its configuration, its heads, and the format and columns of each layer tensor.
A machine without cards, or a daemon whose cards are off, previews a plan on the host.
A load that runs out of memory takes a later rung, which the preview does not show.

Each kind of model is previewed from its own load:

| Kind | What the preview reports |
|---|---|
| A model the language model route places by layers | The plan of that route. |
| A wide residual of that route | The plan, and the routed experts the load then keeps in the room each card leaves. |
| A wide-residual checkpoint directory | The plan its load builds from the shards' bytes and its own offer of the cards. |
| An encoder-decoder checkpoint directory | The plan its load builds for both stacks from its own demand. Its cache is F32, for the positions its configuration declares. |
| A file its own loader places whole | One block of the file's bytes, on the device the ladder builds it on. |
| A text-image pair | One block of its weights. The pair is offered no card and runs on the host. |

A load short of room first takes room back from the other models on the cards.
It takes the memory they keep for later requests, then unloads the idle models, the least recently used first.
The preview counts what the load would take back, without asking any model for anything.
It then reports the plan on the cards with that room given back.
A model counts the conversation states it keeps.
It does not count its pools, its recorded graphs or its extra expert slots, so a load may take back more than the preview counts.
A busy model gives nothing back in the count.

| Field | What it holds |
|---|---|
| `model`, `architecture` | The name asked for and the architecture the header declares. |
| `layers` | The repeating blocks the plan divides. |
| `weight_bytes` | The bytes of weights the devices and the host place together. |
| `context_length` | The tokens the cache is built for, the window a request may open. |
| `kv_format` | The cache element format: `q8_0`, `q4_0`, `f16` or `f32`. Empty for a model without a cache, whose `context_length` is 0. |
| `devices` | Each device the layers cross, in order: `device` (`CUDA`, `Vulkan`, `OpenCL` or `CPU`), `index`, `layers` as `[first, end)` ranges with the end excluded, `weight_bytes`, `kv_bytes` at the planned context, and `offered_bytes` for a device other than the host. |
| `devices[].expert_bytes` | Present for a wide residual: the bytes of routed experts the card keeps in the room the plan leaves, counted in its `weight_bytes`. A card the plan gives no layer is listed with these experts alone. |
| `host` | What stays in host memory: `layers` it runs, `weight_bytes` no device holds and `share` of all the weights, from 0 to 1. The routed experts the plan keeps in host memory count here, not on the card of their layer. |
| `refused` | Present when the allowed backends refuse every plan. |
| `warnings` | Present when a device's `weight_bytes` exceed its `offered_bytes`, 1 line per device. |
| `reclaimed` | Present when the load would take room back first: `models`, the idle models it unloads in order, and `cards`, each card's `index` and the `bytes` it gets back. |

The experts of a wide residual are sized as the load sizes them.
A card's room is the bytes it offered less its weights, its cache and a request's work.
A model that holds its whole stack adds the cache room the working window leaves.
The experts fill the rooms card by card, rank by rank across the layers.
The load then keeps experts only on a card its measure finds faster than the host.
It also shares the room with the weights every token reads.
The preview cannot measure the cards, so it counts every card as one that keeps experts.

A model that is not found answers 404.
A model the load would refuse answers 400 with the reason.
`loken fit <name>` asks the daemon this route and prints the answer as a table.
Its first line names the model, its architecture, its layers and its weights.
The second gives the context and the cache format.
Each row then gives a device, its layer ranges, its weights, its cache and what it offered.
The last lines give the host's share, the routed experts kept in card room, what the load takes back, and the warnings.

