# Models

## Formats and stores

| Store | Layout | Formats | Named as |
|---|---|---|---|
| Ollama | `manifests/` and `blobs/` under `ollama_models_dir` | GGUF, with the template, system prompt and parameters of the manifest | `name:tag`, as in `qwen3:0.6b` |
| Hugging Face | The cache layout under `huggingface_models_dir`, or its `hub/` subdirectory | safetensors, and the `.pth` archives some media families ship | `owner/repo`, as in `Qwen/Qwen3-0.6B` |
| Bare file | A GGUF at the root of the Hugging Face store | GGUF | Its file name, with or without a tag |
| Piper voice | `piper/<voice>/` beside the Hugging Face store, outside its `hub/` | `<voice>.onnx` and its `<voice>.onnx.json` | `piper/<voice>` |

| Command | Effect |
|---|---|
| `loken pull <name> --source ollama\|huggingface` | Fetches into the matching store. An Ollama tag comes whole. A Hugging Face repository brings its safetensors, GGUF, bin and JSON files |
| `loken list` | Prints what both stores hold |
| `loken delete` | Removes a model |
| `loken fit <name>` | Prints where a load would put the layers on the daemon's devices, the host's share and the context that fits, without loading. `<name>` is a GGUF file or split set, an Ollama package, a safetensors directory or a repository in the Hugging Face cache. The plan comes from the function a load runs, so the table and `POST /api/models/plan` give the same numbers. A machine without cards gets a plan on the host. See [Placement preview](API.md#placement-preview) |

A `.pth` archive that a media family needs is placed in the store by hand.  
A request that names a model not yet loaded loads it.
A model stays resident for the keep-alive the daemon was started with.
When the keep-alive ends, a language model whose files fit the host memory budget sleeps.
A sleeping model keeps its files read into host memory and releases the card memory.
A model in GGUF keeps every part of its set, the draft head beside it, its vision projector and its tokenizer files.
A checkpoint directory keeps its safetensors shards and its JSON files.
The next request loads it from that memory, without reading the disk.
A model that does not fit is unloaded.
An unload by name also frees a sleeping model.
A sleeping model's files give way when the host runs short: for a load, for the state cache, or for the host needs of a model that runs.
The oldest sleeping model goes first and loads from disk when it is asked for.

Quantisations are read as the file carries them.  
On a card, the block formats run through their own kernels.  
On the host, they need AVX2 (see [Building](BUILDING.md)).

| Tensor formats a GGUF may carry | |
|---|---|
| Float | `F32`, `F16`, `BF16` |
| Legacy blocks | `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1` |
| K-quants | `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K` |
| Codebook | `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `Q2_0` |
| Ternary | `TQ1_0`, `TQ2_0` |
| Others | `MXFP4`, `NVFP4`, `I8` (raw bytes, the fp8 engram rows and their scales) |

The codebook formats from `IQ2_XXS` on, `IQ1_S`, `IQ1_M` and `TQ2_0` run on a card for the experts, in decode and prefill.  
On the host, the formats from `IQ2_XXS` on run through integer dot products that need AVX2.

A dense projection stored in one of these formats is requantised once at load to `Q8_0` for a card.
The experts keep their format.

`TQ1_0` and `NVFP4` have no card kernel.  
On the host, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0` and `NVFP4` run through scalar integer dot products.  
For a card, the transformer loader requantises each tensor in `TQ1_0` or `NVFP4` once at load to `Q8_0`, the experts included.  
An `NVFP4` weight runs times the `.scale` tensor stored beside it: the host multiplies its products, a card holds it with the scale folded in.  
Another model family decodes such a weight to `F32` on the card at its first product.

A file that stores a tensor in another format is refused with the format's id.

Token and per-layer embedding tables stay as stored, and a lookup decodes the rows it needs.  
A load that rebuilds a weight in another representation logs 1 ledger line with the bytes before and after.

### Pull a selection

`loken pull owner/repo:SELECTOR` keeps the GGUF files of a repository whose directory, or dash-delimited file-name token, equals `SELECTOR` (case-insensitive).
It also keeps the repository's configuration files.

Without a selector, every file is pulled.

Each file is checked against its listed size and its sha256.

| Step | Behaviour |
|---|---|
| Shared | 1 download runs per file. A pull of a file under download joins it and streams its bytes. |
| Client gone | A download goes on when its client leaves. A later pull joins it, or finds the file in place. |
| Partial | The bytes go to `<file>.partial`. The spans held are kept in `<file>.partial.spans`, written before the first byte. A later pull resumes each span with a `Range` request. A partial file without its spans file starts over from the first byte. |
| Connections | A pull starts with 1 connection. While the source answers ranges, it adds 1 connection at a time, as long as the last one raised the total rate. A connection that ends takes a span nobody fetches, or the upper half of the largest span left. |
| Cut | A connection that drops after bytes arrived is resumed at once with a `Range` request from the bytes held. |
| Stall | A connection that brings no byte for 8 times its longest gap, and for at least a measuring window, is replaced the same way. |
| Slow | A connection under 1/8 of the best connection rate of the download is replaced the same way. |
| Retry | A request that fails, or a server error, is sent again after a wait that doubles. A pull fails once the wait passes its bound with no byte arrived. |
| Refused | A file answered 401 or 403 names the repository gated: accept its terms and give the hub token. A pull that fails leaves no empty repository directory in the store. |
| Check | The file is hashed in order while it arrives. The bytes left are hashed once every byte is in, and the progress frames then have the status `verifying` and count the bytes hashed. The file takes its name once its size and its sha256 match. A mismatch fetches the file once more. |

A pull follows the daemon's streamed progress.
It stops when no frame arrives for 8 times the longest gap seen.
A lost stream is followed again: the CLI sends the pull once more, and the daemon joins the download under way.
The pull fails when 2 streams in a row are lost at the same frame.  
A repository that holds a model GGUF and its `mmproj` resolves to the model file.

### Split GGUF

A GGUF split into parts by `gguf-split` is read as 1 model on the generic route.  
The loader takes the first part's metadata and the union of the parts' tensor directories.
Each tensor is read from the part that holds it.

| Rule | Detail |
|---|---|
| Name | The first part names the set |
| Missing part | A part whose siblings are missing is refused |
| Placement | Layer by layer. A set is never split tensor-parallel, even when it does not fit 1 card |
| Vision tower | Read from the first part only. A set whose `v.*` tensors sit in another part is served as text, and the log says why |

### Mixture variants

A mixture model may be served from several GGUF files of 1 checkpoint, each quantising the routed experts to its own format.

The mixture model's Ollama manifest names the first file as its model layer.  
Each further file is a layer of media type `application/vnd.loken.image.model.variant`.  
`/api/tags` lists the tag like any other.

```json
{"layers": [
  {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:<iq2 file>", "size": 374255419392},
  {"mediaType": "application/vnd.loken.image.model.variant", "digest": "sha256:<iq3 file>", "size": 437973673600}
]}
```

Every tensor is read from the first file, except the routed experts.
The placement reads the routed experts expert by expert, from 1 file or another.

The placement fills the tiers that keep routed experts in routing-heat order: the cards, then the host tier.
The heat is the model's routing profile in `profiles/` of the data directory.
The routing prior orders the experts the profile never counted, and every expert when there is no profile.
The prior is the one the file records, else the one a companion GGUF of the model declares.
A wide-residual model keeps its hottest routed experts on a card when the load measures the card faster than the host's cores on a token's experts.
The host then keeps, per layer, the experts its rows routed to most recently, as many as its memory holds beside a request's needs.
Every other routed expert is read from the file at its use and leaves the page cache after it.
The card keeps them in the room it has left after the token mixers, the cache and a request's work.
Every card the load was offered takes part, the cards the plan leaves out included.
A card outside the plan keeps routed experts only: its room is its free memory less a request's work.
The cards take the experts in heat order, the first card by ordinal the hottest, the next card the next ones.
Each card runs its experts on a thread of its own, beside the host's cores.
In a forward of several rows, a card the load measured faster also runs experts it does not keep, after its own.
Their blocks go up from the host's memory, run over all their rows and are dropped.
The load's measure gives the cost of each side: the upload rate, the card's product and a host core's product.
In a prompt forward, each cost then follows the last prompt forward that measured it.
In a prompt forward, a card whose reads end before its own experts reads while those run.
A card whose reads outlast its own experts reads after them.
A verify forward of drafted tokens prices each cost by its average since the load, and reads after the card's own experts.
The experts go, the most rows first, to the card or the host core that finishes them soonest.
A batch in transit takes what the card has free at that moment.
An expert a card read from the file past the page cache does not join the experts the host keeps.
A card reads through the page cache the experts in transit the host keeps after the prompt.
In a prompt forward, the outputs of a card's experts come down through the page-locked buffers of its reads, once those are open.
An expert that does not fit, or whose batch fails, runs on the host.
A decoded row moves no expert.
The weights every token reads take their part of the room of the plan's card first: the output projections, the shared experts, the routers and the head.
The load times each kind on the host and on the card, and keeps it on the card when a byte of it saves more host time than a byte of routed experts.
The load log names what it measured and kept.
An expert on a card gives the bits it gives on the host.
The other routed experts run on the host's cores, read from their file.
The `fidelity` level in [Configuration](CONFIGURATION.md) picks the file:

```mermaid
flowchart TD
  A(["Routed experts, hottest first:<br/>profile, else the file's prior"]) --> B{fidelity}
  B -->|reference| L(["Largest file<br/>for every expert"])
  B -->|balanced| C{Room left<br/>on a card?}
  B -->|fast| S(["Smallest file<br/>for every expert"])
  C -->|yes| P(["Card keeps it,<br/>file with the most bytes"])
  C -->|no| H(["Host tier or disk,<br/>file with the fewest bytes"])
```

At `balanced`, each tier takes the file that suits its compute:

| Tier | File an expert comes from | Reason |
|---|---|---|
| Cards, while they have room | The file that stores it in the most bytes | A card computes an expert at the same speed whatever its format |
| Host tier, or read from disk | The file that stores it in the fewest bytes | The host's cores read every byte of an expert at each use |

A further file is refused at load, with what differs, unless it matches the first file on all of these:

- `general.architecture` and `tokenizer.*` metadata.
- The routed experts (layer, projection and expert), at the same shapes, stacked or 1 tensor each.
- Every other tensor of the first file, at the same shape, format and bytes.

A table read row by row (the engram tables) is compared on evenly spread spans.  
Tensors that only the further file carries are ignored.  
The generic route reads this layout for a wide-residual model, DeepSeek V4.1 among them.
Another model's further files are left unread, and the log says so.

### Convert a checkpoint

`loken convert` writes a GGUF file of a safetensors checkpoint that the generic route serves.
The generic loader builds the same model from the file as from the checkpoint.

| Element | Content |
|---|---|
| Keys and tensor names | Those the generic loader reads the checkpoint with |
| Chat template | The checkpoint's `tokenizer_config.json`, else its `chat_template.jinja` |
| Model name | The last segment of the checkpoint's Hugging Face id |
| Query and key rows | Reordered when the architecture pairs rotary lanes otherwise than the checkpoint |
| Routed experts | `--gate-up` and `--down`, the `--always-read` format when not given |
| Other large matrices | `--always-read` |
| Other tensors | F32 |

The file holds every layer.
A checkpoint is refused when a GGUF file cannot describe its model.
That is a class without an output head, a token table or a final norm, or a class that runs the error-function GELU.
A block-scaled checkpoint, which carries `inference/config.json`, is converted as the next section says.

`loken calibrate` records what the large projections of a checkpoint converted this way see over the given texts.
The model runs on the host, its layers placed by the hetero plan.

| Record | Rows it keeps |
|---|---|
| `blk.N.attn_q` | The input of the attention's query, key and value projections |
| `blk.N.attn_output` | The input of the attention's output projection |
| `blk.N.ffn_up` | The input of the feed-forward's gate and up projections |
| `blk.N.ffn_down` | The input of the feed-forward's down projection |
| `blk.N.ffn_inp` | The input of the routed experts |
| `blk.N.ffn_gate_up_exps.E` | The rows routed to expert E |
| `blk.N.ffn_down_exps.E` | The rows expert E hands its down projection, times their route weight |
| `blk.N.ffn_down_exps` | The importance of every down projection of the layer, without rows |

The rows a record keeps fit in half the host memory available once the model is loaded, unless `--rows` sets them.
`loken convert --calibration <name>` fits each format that takes an importance to the record.
A routed expert is quantised with its own rows, or with those of its layer when it saw too few.
A matrix whose input the record holds is quantised with that record.
A format that takes no importance writes the same bytes with the record as without.

### Convert DeepSeek V4.1

`loken convert` writes a DeepSeek V4.1 file in llama.cpp's `deepseek41` layout.
llama.cpp and the engines that vendor it load that file.

| Element | Content |
|---|---|
| Keys and tensor names | llama.cpp's |
| Model name | The last segment of the checkpoint's Hugging Face id |
| Vocabulary | llama.cpp's arrays, beside the checkpoint's own `tokenizer.json` |
| Engram tables | 1 `per_layer_token_embd` table in `Q8_0` |
| Engram layer weights | Each layer's query and key weights, stored as their product |
| Routed experts | The formats asked for |
| DSpark draft | Stored apart as `<name>:<tag>-dspark`, the companion the loader reads for `<name>:<tag>` |

A partial conversion of layers `0:N` is a model of N + 1 layers that llama.cpp loads as such.

The model file is read and written by the generic block-scaled reader and its streaming driver.
The calibration, the DSpark draft and `--complete` run on the generic route too.

The route still reads the files loken wrote before, under `deepseek_v41` and its own names.  
A file that `--complete` lays out is loken's own layout, not llama.cpp's.

### Draft head

A checkpoint may ship a draft head that the served file leaves out: the multi-token-prediction layer of the wide-residual family.
The loader reads it from a companion file, `<stem>.mtp.gguf`, in `draft-heads/` of the data directory, else beside the model.

A checkpoint directory that stores a next-token layer after its last block carries its draft head itself.
GLM-5.3 is one: its layer 78 is read as the head, with its `eh_proj`, `enorm`, `hnorm` and `shared_head.norm`.

The stem is that of a split's parts.
A model without the companion decodes without a head.
The model and its companion load as 1 split set, so the placement never splits them tensor-parallel.

`loken draft-head <repo> <out.gguf>` writes the companion from the checkpoint's `mtp.*` tensors.
It fetches them by range requests and keeps them as released: the checkpoint's names, shapes and bytes.

The file carries `general.architecture` and `general.name` and nothing else.
This layout is loken's own.

At load, the loader:

- Lists the head under the model's names, its layer `blk.N.*` with N the model's layer count.
- Splits the fused indexer projection and the expert stacks by rows.
- Reads each norm scale as stored plus 1.
- Quantises a matrix as it reads it.

## Language models

1 generic transformer reads its shape from the checkpoint, so a family is a row.

| Line | Architectures as the GGUF header declares them |
|---|---|
| Llama and its distils | `llama`, `mistral`, `mistral3`, `yi`, `falcon`, `falcon3`, `internlm2`, `stablelm` |
| Qwen | `qwen2`, `qwen3`, `qwen3moe`, `qwen35`, `qwen35moe`, `qwen3next`, `qwen4exp` |
| Gemma | `gemma`, `gemma2`, `gemma3`, `gemma4` |
| Phi | `phi`, `phi2`, `phi3`, `phi4` |
| Granite | `granite`, `granite3`, `granitemoe` |
| OLMo | `olmo2`, `olmoe` |
| Others | `gptoss`, `lfm2`, `lfm2moe`, `nemotron_h_moe`, `smollm3`, `starcoder`, `starcoder2`, `glm4`, `chatglm`, `ernie4_5`, `dbrx`, `glm_moe_dsa`, `mpt`, `orion` |
| DeepSeek V4.1 | `deepseek41`, and `deepseek_v41` for the files loken wrote before |

Mixtures route their experts on the card.
When the model does not fit, only the experts spill.

A checkpoint that stores its weights as fp8 with a scale per 128 by 128 tile is read in place on the host.
The tiles stay in the mapping of the shards, and the experts a token routes to are read from the disk when the page cache does not hold them.
GLM-5.3 and Mistral Large 4 are read this way from their published checkpoints.

The recurrent hybrids carry recurrent blocks beside attention:

| Block | Architectures |
|---|---|
| Short convolution | `lfm2`, `lfm2moe` |
| Delta rule | `qwen35`, `qwen35moe`, `qwen3next`, `qwen4exp` |
| Mamba2 | `nemotron_h_moe` |

Reasoning models return their thinking apart from the answer on every surface.  
`gptoss` speaks Harmony and is read as such.

### DeepSeek V4.1

DeepSeek V4.1 loads through the generic route as a wide-residual model.
The hyper-connection tensors of the file or the checkpoint directory select its layers.
The routed experts stay in the file, which may be split, and are read as routing asks for them.
The placement plan decides which layers sit on the cards.
The card tier keeps the busiest routed experts on a card when the card measures faster than the host.
A card the plan leaves out keeps routed experts too, the next ones in heat order, and no cache.
It takes a layer's feed-forward input and gives back the outputs of its experts.
A run on it that fails leaves those experts to the host for the step.
The card then drops its coldest experts before the next forward until the run's bytes are free.
The card of a layer's token mixer also keeps the layer's output projection, shared expert and router when the load measures that they save more there than routed experts.
Until a sequence passes the working window, these weights and experts also take the card room kept for a larger cache.
They share it in 1 ranking, by the host time a byte saves on the card.
A forward that needs that room takes it back first: the card drops what saves the least per byte, coldest experts and cheapest weights alike.
A prompt also reads the card's free memory first and takes back what the request's work and the prompt's cache would lack.
A prompt that still runs out of card memory gives back all the lent room and runs again.
The host runs each dropped weight from then on, as it runs a weight the load leaves on the host.
The next load places them again.
A decoded row's router runs on the card with the host's bits, so the card never changes the experts a row routes to.
A packed weight on the card runs the fastest of its products that is no farther from the exact product than the host.
Products whose measured times differ by less than their measured noise are tied.
A tie falls to the product nearest the exact one, so the timing noise of a load does not change the text.

A routing prior that the file lacks is borrowed from a companion GGUF, found by the metadata it declares.

The companions of a model in an Ollama store are the files its manifest names.
They are the further layers of its manifest and the model of its `<tag>-dspark` manifest.
Another model's blob in the same `blobs/` directory is never one.
A model file outside a store takes its companions from its directory.
A companion declares a draft or a routing prior and no vocabulary.
The catalogue does not list a companion.
A request that names one is served by the model that reads it, and answers under that model's name.
When several models read it, the model whose blob a further model layer of its manifest names serves it.
Without such a layer, the model whose `<tag>-dspark` manifest it is serves it.
Else the first of them in catalogue order serves it, and the log names it.
A companion that no model in the store reads is answered 404.

Across machines, the model splits into runs of layers as a dense stack does, see [Cluster](CLUSTER.md#planning-a-cut).

### Vision and speech in

| Input | Families | Transport |
|---|---|---|
| Vision | `moondream`, `pixtral`, the Qwen vision lines (`qwen25` vision, `qwen3vl`, `qwen35`) | Base64 in the request, on all 3 surfaces |
| Video clip | The Qwen vision lines | A base64 `data:` URL in a `video_url` part of `/v1/chat/completions`, or `videos` of an `/api/chat` message. A remote clip and an `input_video` part of `/v1/responses` are refused |
| Speech | `voxtral`, `ultravox` | Base64 clip in a chat turn |

A Pixtral tower comes from one of 2 sources:

- The `mmproj*.gguf` beside a text GGUF.
- A native layout whose `params.json` declares a `vision_encoder`, as the Mistral Large 4 checkpoint does.
  Its tower merges each square of `spatial_merge_size` patches into one row.

A Pixtral image opens the last user turn of the prompt, right after its `[INST]`.

A Qwen vision prompt gives the tokens of an image or of a frame of a clip the positions of their grid.
The position of the next token then runs behind the cache length.
Such a request decodes one step at a time, streamed or not, without the recorded step and without drafts.

A model whose files carry a speech tower lists `audio` among its capabilities.
The tower comes from one of 3 sources:

- The `mmproj*.gguf` beside a text GGUF.
  `clip.projector_type` names the family.
- A checkpoint directory whose `config.json` declares an `audio_config`.
- A native layout whose `params.json` declares the tower under `multimodal`, as `whisper_model_args` for Voxtral.

Ultravox ships only the tower and the projector.

Ultravox names its text model by `text_model_id`, which the loader looks up in the hub cache by id, else by name under any owner.

Ultravox's safetensors are served through the dense checkpoint route below, so no GGUF is needed.
Pulling the checkpoint pulls that text model too when the cache holds no copy of it.  
A gated id needs a token, or a copy pulled under another owner.

The tower is placed after the text model, on a card the text model does not use when there is one.

A clip arrives base64 as an `input_audio` part of `/v1/chat/completions`, or in `audios` of an `/api/chat` message.
Any container the server decodes is accepted.

The clip is mixed down and resampled to the tower's rate.
Clips over 30 s are encoded window by window.

The clip's embeddings take the place of 1 marker in the prompt.
The clip counts against the context window and in `prompt_tokens` and `prompt_eval_count`.  
A request that carries a clip is not served from the prompt cache and takes no grammar.

### Dense checkpoints

A directory of `config.json`, a tokenizer and safetensors shards is served through the generic route, as a GGUF file is, when its `architectures[0]` is a text class of the [architecture table](ARCHITECTURES.md#architecture-table).
A class that another route serves, such as a speech talker, is refused with the route that serves it.
The shards hold `F32`, `F16` or `BF16` tensors.
They may also hold the experts of `gptoss` in MXFP4 blocks, or fp8 weights with a scale per square tile.
Routed experts stored in fp8 with a scale per square tile stay in the mapping and run on the host, whatever device holds their layer.
A vendor's release that keeps `config.json` and `params.json` beside `consolidated*.safetensors` is read with the tensor names of its class, Mistral Large 4 among them.

Shapes come from the configuration.  
Tensors are read in their stored width.  
A long-context rope declared there becomes the frequency table that a GGUF file would carry.

The projections of a float checkpoint run in their stored format when the placement fits it, on the host and on every card family.
The layers a card takes fit as stored.

The layers the host keeps are weighed against the memory it can give.
A checkpoint that does not fit is rebuilt once at load, in the widest format that does:

| Rung | Projections | Feed-forward output |
|---|---|---|
| 1 | As stored (`F32`, `F16`, `BF16`) | As stored |
| 2 | `Q8_0` | `Q8_0` |
| 3 | `Q4_K` | `Q6_K` |

The load log says which rung runs, and `/api/ps` reports it as `details.running_format`.  
A float output head on a card runs in `F16` at `balanced` and `fast`, and as stored at `reference`. The load log says which.
A GGUF file with block projections rebuilds its stray float matrices in `Q8_0`, or in `Q4_K` when its stack spills to the host.

| Backend | Float matrix behaviour |
|---|---|
| Vulkan | A `BF16` or `F32` matrix runs the mat-vec kernel at every token count. Only `F16` has a mat-mat kernel |
| OpenCL | The kernels do not read `BF16`. A `BF16` matrix kept as stored runs there widened to `F32`, and the load log says so |

Z-Image holds each projection on a CUDA, ROCm or OpenCL device in the narrowest form exact for its stored values: `BF16`, then `F16`, else `F32`.
Its blocks on the host hold each projection in the same form, and the host products read it with `F32` rows.
Its caption encoder on the host holds each projection in its narrowest exact form too.
On the host the caption encoder is built for a prompt the cache lacks, and dropped once it has read it.
The placement weighs each projection in the form it is held in.
A narrower form than the stored one goes in the conversion ledger.
The load log and `/api/ps` name the formats the blocks run in.

The Wan 1.3B video DiT holds each block projection in the narrowest form exact for its stored values, on a card and on the host.
Outside the `reference` level the host holds the block projections of an F32 checkpoint in F16.
A narrower form than the stored one goes in the conversion ledger.
A projection merged with an adapter is held in the form of its stored values, rounded once, and the ledger says so.
The load log names the formats the blocks run in.

An audio decoder with weight-normed convolutions fuses each kernel in `F32` at load.
On a CUDA or ROCm card the fused kernel is held in `F16`, the form the convolution products read.
That rounding goes in the conversion ledger.
At the `reference` level the ACE-Step decoder holds its fused kernels in `F32` on a card.
The ACE-Step load log names the format its decoder runs in.

The T5 text encoder of Flux is held in `BF16` on a card outside the `reference` level, and in `F32` on the host and at `reference`.
A form other than the stored one goes in the conversion ledger, and the load log names the form.

A safetensors checkpoint of Flux, FLUX.2, Qwen-Image or Boogu is rebuilt in a block format at every load.
Each rebuilt matrix goes in the conversion ledger, and the load log names the stored and the running formats.

A layer on Vulkan or OpenCL runs its projections in the format the rung and the fidelity level give every layer.

The expert stacks of a mixture-of-experts checkpoint follow the kernels instead.
A stack runs as stored where a kernel of its device reads that format.

On the host that includes `F32`, through the dense expert product.
That product copies the stack on each call, so a large stack runs slowly there.
`F16` and `BF16` stacks are rebuilt in `Q8_0`.

A rebuilt stack goes in the conversion ledger, and the load log sums the ledger.
`/api/ps` names the formats of the expert stacks after those of the other projections.

### Encoder-decoder models

A checkpoint directory whose `config.json` sets `is_encoder_decoder` is served as a text-to-text model when its tensors follow the T5 or the BART layout.

| Layout | Checkpoints read |
|---|---|
| T5 | T5, T5 v1.1, FLAN-T5 |
| BART | BART, mBART |

| Element | T5 layout | BART layout |
|---|---|---|
| Positions | A relative bias per head, bucketed by `relative_attention_num_buckets` and `relative_attention_max_distance` | A learned table per stack. The rows it holds beyond `max_position_embeddings` come first, and position 0 reads the next one |
| Norms | Scale only, before each sublayer, with `layer_norm_epsilon` | A scale and a bias. Before each sublayer and after each stack when the checkpoint holds a stack norm, as mBART does. After each sum otherwise, as BART does |
| Token rows | As stored | Scaled by the square root of `d_model` when `scale_embedding` is set, then normed when the checkpoint holds `layernorm_embedding` |
| Attention | Projections without bias, scores unscaled | Projections with a bias, queries scaled by the head width to the power of minus one half |
| Feed-forward | `feed_forward_proj`: ReLU, or a gated tanh GELU for `gated-gelu` | `activation_function` |
| Head | Tied to the token table and scaled by `d_model` to the power of minus one half, unless `tie_word_embeddings` is false | Tied to the token table, plus `final_logits_bias` when the checkpoint holds it |

The decoding reads these keys from `generation_config.json` first, then from `config.json`.

| Key | Effect |
|---|---|
| `decoder_start_token_id` | The token the decoder reads first. `bos_token_id` when the key is absent |
| `forced_bos_token_id` | The token the decoder writes first, as mBART writes its target language |
| `eos_token_id` | The token that ends the answer |
| `bad_words_ids` | Each entry of one token is never written |

A model with a position table writes no more tokens than the table has rows.

The layers of the encoder and of the decoder are placed as one stack through the generic hetero route, the encoder's first.
The token table, the position tables and the head sit on the device of the last layer.

| Tensor | Held in |
|---|---|
| A projection or the token table stored in `BF16` or `F16` | Its stored format |
| A projection or the token table stored in `F32` | `F32` on the host and at the `reference` level. Half precision on a card at the other levels |
| The feed-forward output projection of the T5 layout | Never `F16`, as in the reference: `F32` when stored in `F16`, `BF16` where the others go half |
| Norms, biases, position tables | `F32` |

The stream between the layers runs in `F32`.
The placement counts each tensor at the width it is held in.

The encoder reads the whole prompt once per request.
Each decoder layer projects the keys and values of the encoder's output once per request, and keeps them for every step.
The decoder's own keys and values grow by one row per token.

| Route | Encoder input |
|---|---|
| `/v1/completions`, `/api/generate` | The prompt |
| `/v1/chat/completions`, `/api/chat` | The last user message, when the checkpoint declares no chat template |

The answer is the decoder's output, up to its end-of-sequence token.
No cache is kept between requests.

### Embeddings and reranking

| Model | Route |
|---|---|
| BERT-shaped encoders (`nomic`, `bge` and the like) | `/v1/embeddings`, `/api/embed`, `/api/embeddings`, `/v2/embed` |
| Qwen3-Reranker checkpoint | `/v1/rerank`, `/rerank`, `/v2/rerank`, `/score`, `/v1/score` |
| CLIP or SigLIP checkpoint directory | `/v1/embeddings`, `/v2/embed`, texts and images in 1 space ([guide](https://loken-ai.github.io/loken/embeddings/)) |

## The qwen4exp family

The generic transformer reads the architecture from the file.

| Element | Read from the file |
|---|---|
| Wide residual (hyper-connections) | The stream count and the low-rank width, with the mixers that replace the layer norms and the output mixer. Mixers and tables stored in BF16 or a block format are read as stored |
| Layer pattern | 1 indexed-attention layer after every `full_attention_interval` layers, the others delta-rule (3 delta-rule layers, then 1 attention layer, in the files measured) |
| Indexed attention | The indexer's head count, key length and top-k, and the per-layer compress ratio |
| Experts | Routed and used counts, expert width, a shared expert with a scalar gate. 160, 256 and 512 routed experts have been loaded |
| N-gram table | 1 table at the layer `ple.layers` names, 16 heads over bigrams and trigrams. It is read by row from the mapping and never staged on a card |

The files measured all load through the generic route:

| File | Experts | Parts | Size |
|---|---|---|---|
| Q4_K_M | 160 | 1 | 28.4 GB |
| IQ1_M | 256 | 2 | 58.4 GB, 28.8 GB of it the n-gram table |
| UD-Q4_K_XL | 512 | 4 | 111 GB |

The experts stay in the file's mapping.

A card holds a cache of the hot ones per layer, and the rest run on the host beside it.

A wide prompt batch streams the layer's experts to the card through 2 buffers when that costs less than running its rows 1 by 1.
Host memory is admitted against the bytes the process owns.

Limits and measurements are in [Status](STATUS.md#the-qwen4exp-family).

## Image

The `model` of an image request names a checkpoint: a repository id, its name without the owner, or a catalogue entry such as `flux-schnell` or `z-image-turbo`.
The checkpoint's own files say which family it is: the diffusers `_class_name` of `model_index.json` or of its denoiser, else the names of its tensors.
A loader that lacks a file says which one it looked for.

| Family | Declared by | Files |
|---|---|---|
| FLUX.1 | `FluxPipeline`, `FluxTransformer2DModel` | `black-forest-labs/FLUX.1-schnell`, with the T5 and CLIP encoders it references |
| FLUX.2 klein | `Flux2KleinPipeline`, `Flux2Transformer2DModel` | The klein checkpoint and its Qwen text encoder |
| Z-Image | `ZImagePipeline`, `ZImageTransformer2DModel` | `Tongyi-MAI/Z-Image-Turbo` |
| Qwen-Image | `QwenImagePipeline`, `QwenImageTransformer2DModel` | The Qwen-Image checkpoint and its text encoder |
| SDXL | `StableDiffusionXLPipeline`, or the tensor names of a single file | An SDXL checkpoint in safetensors, adapters through `/v1/loras` |
| Boogu | The tensor names of its file | The Boogu checkpoint |

An SDXL checkpoint's UNet and text towers are held in the float format it stores.
Its VAE is held in F32.

Image parity across machines is a hash of 1 render per family.
The hash depends on the placement, see [Status](STATUS.md).

## Video

`wan` produces clips conditioned on text or on an image, with the umT5 encoder the family ships.  
`POST /api/video/plan` returns what a clip of a given length costs before rendering it.

## Audio

| Task | Family | `model` |
|---|---|---|
| Transcription | Whisper | `whisper-1`, `whisper-small`, `whisper-medium`, `whisper-large-v3`, and distil checkpoints in safetensors by their repository. A CTranslate2 conversion is refused |
| Speech | Parler-TTS | `tts-1`, `tts-1-hd`, `parler-tts/parler-tts-mini-v1`, `parler-tts/parler-tts-large-v1` |
| Speech | Piper | `piper/<voice>`, as in `piper/fr_FR-tom-medium` |
| Speech | Pocket-TTS, Kyutai | `pocket-tts`, `kyutai` |
| Speech | Qwen3-TTS | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`, `Qwen/Qwen3-TTS-12Hz-1.7B-Base`, `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`, by their repository |
| Speech | StyleTTS2 with an iSTFTNet decoder (Kokoro) | `hexgrad/Kokoro-82M`, or `hexgrad/Kokoro-82M-<voice>` |
| Music | ACE-Step, Stable Audio | `acestep`, `stable-audio` |
| Sound effects | EzAudio | `ezaudio` |
| Separation | Mel-Band RoFormer | `/v1/audio/separate` |

The OpenAI voice names (`alloy`, `echo`, `fable`, `onyx` and the rest) are accepted and mapped.
`GET /v1/audio/voices` lists what the resident model offers.

### A Qwen3-TTS voice that stays the same

A Qwen3-TTS request names its checkpoint as `model`, or a stored voice as `voice`.
`language` takes a BCP 47 code or a name the checkpoint lists.
Without `model`, a stored voice is spoken by the checkpoint that made it.
Without `model` and without a stored voice, `language` `en` or `fr` picks Kyutai.
Another language without `model` is refused.

| Voice | Request | Same voice from 1 text to the next |
|---|---|---|
| A speaker the CustomVoice checkpoint names | `model` the CustomVoice checkpoint, `voice` a name `GET /v1/audio/voices` lists, `instructions` an optional style | Yes |
| A stored voice | `voice` its id | Yes |
| A voice described in words | `model` the VoiceDesign checkpoint, `voice_description` | No |

`POST /v1/audio/voices` makes a stored voice once, with the speaker encoder of the Base checkpoint.
It takes a clip under a consent, or a description that the VoiceDesign checkpoint speaks first.
A stored voice keeps the speaker embedding of its clip, not the clip.
The same request without `seed` gives the same audio.
[API](API.md#speech-requests) lists the fields each kind of checkpoint takes.

### A voice that is a style vector

A StyleTTS2 checkpoint with an iSTFTNet decoder is known by the `istftnet` and `plbert` objects of its `config.json`.
Its voices are the files of its `voices/` directory, all read at load.

| Field | Reads |
|---|---|
| `voice` | A file of `voices/` by its stem, as `af_heart`. An OpenAI name such as `nova` takes the file that ends in `_nova`. Absent, `af_heart`. A voice named after `model` wins. |
| `language` | `en`, `en-gb`, `es`, `fr`, `hi`, `it` or `pt`. Absent, the first letter of the voice gives it. |
| `speed` | The pace of the model itself, not a resampling. |
| `seed` | Absent, a hash of the voice name. The same request gives the same audio. |

English is phonemised by misaki's lexicons, rules and tagger, built into loken.
The other languages need `espeak-ng` installed: it runs as a separate program.
A long text is cut at its line breaks, then at the punctuation that keeps each chunk within what the encoder reads.
Nothing is cut off.

## Time series

A forecaster answers `POST /v1/forecast` (see [API](API.md)) and is named by its repository.
Its configuration says which network it is.

| Family | Repositories | Reads | Horizon |
|---|---|---|---|
| Chronos-2 | `autogluon/chronos-2-small` and the other sizes | 1 series | What 1 pass answers |
| Timestral | `mistralai/Timestral-5M`, `-28M`, `-123M`, `-209M` | 1 series, past and known covariates, numeric or categorical | Up to the context length, 1,024 steps per block |

A Timestral forecast reads the last 32,768 points and answers 21 quantile levels, 0.01 to 0.99.
A horizon longer than 1 block is decoded block by block, each block's median read back as context.

The forecast is averaged with the reflected forecast of the negated series.  
The forecast is clipped at zero when the context never goes below it.

A categorical covariate is encoded by the mean of the series over each category.

The 4 checkpoints match the reference library within 5e-4 of the largest quantile on the fixed set of the Timestral gate.

## What a request may not ask for

A family that is not compiled reports its models as unknown.
A media request for a family the build lacks is refused with the feature to enable.
