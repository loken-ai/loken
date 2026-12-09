# Configuration

The daemon reads `config.toml` from the first of these places:

1. its working directory
2. beside the executable, walking up through a build tree
3. the user configuration directory: `~/.config/loken/config.toml`, or `%APPDATA%\loken\config.toml` on Windows

`config.toml.example` at the root of the repository is a working starting point.

Every key is optional.
A key left out takes the default shown.

Logs carry lengths and counts, never a prompt, a message, a transcript or a generated text, at any level.

A component that falls back to the host is admitted against the memory the host can give without swapping, minus a headroom. The headroom is the page cache in active use where the daemon is charged, its memory cgroup or else the host, and the largest burst of memory the daemon was seen to take since it last unloaded a model. Layers placed on the host also count their cache and the work of a forward.
Past that, the request is refused with the figures instead of running in swap.
When host memory is short, a load keeps the weights its files store as views of their mapping, which the kernel drops and reads again from the disk.
A copy built for speed, a fused projection, an interleaved host copy or a float projection rebuilt in fewer bits, is built only while the process has the memory for it.
The load converts and uploads a large tensor by pieces sized from that memory, read from the process's control group as well as from the host.

A health probe or a model listing never waits on a load or a render.
It reports what was last known.

## Top level

| Key | Default | What it does |
|---|---|---|
| `ollama_models_dir` | `~/.ollama/models` | The Ollama-style store of manifests and blobs. A string, or a list: see [Model directories on several disks](#model-directories-on-several-disks). |
| `huggingface_models_dir` | `~/.cache/huggingface/hub` | The Hugging Face store, as a string or a list. A bare GGUF at its root, or under its `hub/`, is found by file name. |
| `data_dir` | `loken` in the cache directory of the user | Where loken keeps its own data: calibrations, routing profiles, draft heads, uploaded files and its measurements. Nothing of loken goes in a model store. |
| `lora_dir` | `loras` beside the first Hugging Face store | Where adapters live. Requests name an adapter, never a path. |
| `speech_lexicons` | none | The pronunciation files read on top of the built-in English lexicon, a string or a list. A file that starts with `<` is read as a W3C PLS lexicon (the format of Amazon Polly, Azure and ElevenLabs), a line with a tab as `TERM<TAB>say|ipa<TAB>TEXT`, any other file as CMUdict. A later file wins. |

### Model directories on several disks

```toml
ollama_models_dir = ["/mnt/nvme/ollama", "/mnt/hdd/ollama"]
huggingface_models_dir = ["/mnt/nvme/huggingface", "/mnt/hdd/huggingface"]
```

The directories of a key form 1 catalogue: listings and loads see the models of all of them.  
List order is the order of preference, so put the fastest disk first.

| Case | What happens |
|---|---|
| A model held by several directories | Listed once, read from the first of them in the list. The log says once which copy is read. |
| A pull | Lands on the directory already holding the model (its manifest or weights blob, its repository) when that directory has room for the bytes it lacks. Otherwise lands on the first directory with room for the whole model. With no room anywhere, it fails and names each directory's free space. |
| A pull that replaces an Ollama model held elsewhere | The manifest in the other directory is removed. Its blobs stay until a delete prunes them. |
| A model built here (`/api/create`, `/api/blobs`, conversions) | Written to the first directory listed. A manifest goes to the first directory holding every blob it names. |
| A copy (`/api/copy`) | Stays in the directory of its source, beside the blobs it shares. |
| A delete | Removes every copy. |

A manifest and every blob it names stay in 1 directory.  
A Hugging Face repository stays whole in 1 directory.

A single string reads as a list of 1.  
Some media families read checkpoints from fixed paths under the store: `boogu/`, `wan/`, `flux-kontext-q4km.gguf` and `qwen-image-edit/`.
These are looked up in the first Hugging Face directory only.
The stored voices and their consents are kept beside the first Hugging Face directory too, see [Stored voices](API.md#stored-voices).

## `[server]`

| Key | Default | What it does |
|---|---|---|
| `host` | `"127.0.0.1"` | Listening address. The address is the security boundary: see [SECURITY.md](../SECURITY.md). An address other than loopback needs `require_auth` or a `[cluster]` secret, else the daemon refuses to start. With the secret alone, other machines reach only the cluster routes and the client routes answer this machine alone. |
| `port` | `11435` | Listening port. |
| `require_auth` | `false` | Demand an API key on every request but the health probes (`/health`, `/ping`). Turn it on before the daemon listens on anything but localhost. Off, the API serves a browser page only from a loopback origin, and only a request addressed to loopback or to this server's own address. |
| `api_keys` | `[]` | Accepted keys, sent as `Authorization: Bearer <key>` or `X-API-Key: <key>`. Empty with `require_auth = true` refuses every request. |
| `allowed_origins` | `[]` | Browser origins allowed when authentication is on. Empty allows every origin, since the key protects the API. |
| `rate_limit_per_minute` | `0` | Requests per minute per client. `0` is unlimited. A client is its API key, or the address of its connection without a key. Each line of a batch counts as a request. |
| `rate_limit_burst` | `10` | Requests that may arrive back to back before the per-minute rate applies. |

## `[inference]`

### Model

| Key | Default | What it does |
|---|---|---|
| `model_id` | `"ollama:qwen3:0.6b"` | The model loaded when a request names none. `loken list` prints the tags on this machine. |

### Fidelity to the published model

| Key | Default | What it does |
|---|---|---|
| `fidelity` | `balanced` | How closely the output follows the published model, against speed and memory: `reference`, `balanced` or `fast`. Any other value is a startup error. The server logs the level and what it chose at start. |

What each level chooses:

| Choice | `reference` | `balanced` | `fast` |
|---|---|---|---|
| Float projections of an F32, F16 or BF16 checkpoint | As stored | As stored when the plan fits with them. Otherwise Q8_0, or Q4_K (Q6_K for the feed-forward output) when Q8_0 does not fit. As stored, read from the file's mapping, when neither fits. The float matrices of a checkpoint that also holds block-format projections take Q8_0 when its stack sits on 1 kind of memory and fits, Q4_K otherwise | Q4_K (Q6_K for the feed-forward output) |
| 4-bit projections of a BitsAndBytes checkpoint | In the width the state names, each value as the reference rounds it | Q4_K, about the size of the stored codes. IQ4_NL when the rows are not whole Q4_K blocks. In the width the state names when they are not whole IQ4_NL blocks either | Q4_K, about the size of the stored codes. IQ4_NL when the rows are not whole Q4_K blocks. In the width the state names when they are not whole IQ4_NL blocks either |
| KV cache format | Full width, on the cards and on the host, attention sinks and gemma4 included | Q8 for a model the quantised kernels serve. F16 on a card and on the host for attention sinks and gemma4 | Q8 for a model the quantised kernels serve. F16 on a card and on the host for attention sinks and gemma4 |
| Float output head on a card | As stored | F16 | F16 |
| Float GEMMs on a CUDA card | IEEE F32 reduction | TF32 and fast BF16 | TF32 and fast BF16 |
| Float GEMMs of an image render on a CUDA card | IEEE F32 reduction | TF32 and fast BF16 for FLUX, IEEE F32 reduction for the other families | TF32 and fast BF16 for FLUX, IEEE F32 reduction for the other families |
| Float GEMMs of a music, sound or video render on a CUDA card | IEEE F32 reduction | IEEE F32 reduction | IEEE F32 reduction |
| Rows of a product over an F16 or BF16 matrix on a card | Read in F32, as a single row is | Rounded to the matrix's format above 1 row for F16, above a few for BF16 | Rounded to the matrix's format above 1 row for F16, above a few for BF16 |
| Rows of a product over an F16 or BF16 weight on the host | Read in F32, the weight widened exactly to F32 | Rounded to F16 over an F16 weight. Read in F32 over a BF16 weight, the weight widened exactly | Rounded to F16 over an F16 weight. Read in F32 over a BF16 weight, the weight widened exactly |
| Block projections of a video checkpoint stored in F32, on the host | As stored, in the narrowest form exact for every value | F16 | F16 |
| Flux T5 text encoder on a CUDA card | F32 | BF16 | BF16 |
| Parler-TTS decoder on a CUDA card | F32, as stored | F16 | F16 |
| ACE-Step audio decoder kernels on a card | F32, as fused | F16 | F16 |
| Stable Audio and EzAudio decoder kernels on a card | F32, as fused | F16 | F16 |
| Projections of Stable Audio, EzAudio and ACE-Step, on a card and on the host | F32 | F16, or BF16 for a matrix with a value beyond the range of F16 | F16, or BF16 for a matrix with a value beyond the range of F16 |
| Whisper projections and decoder cache on a CUDA card | F32 | Half precision for the decoder steps and the head. Half precision for the audio window when the card multiplies it faster | Half precision for the decoder steps and the head. Half precision for the audio window when the card multiplies it faster |
| Rows that cross a cut between nodes, see [Boundary forms](CLUSTER.md#boundary-forms) | As computed, or 16 bits where every value reads back exactly | As computed, or 16 bits when the measured link needs it and its calibrated divergence fits the noise | As computed, 16 bits or 8 bits, as the measured link needs, each only when its calibrated divergence fits the budget of `fast` |
| Context shift | Off | On | On |
| Drafts verified in recorded windows | No | No | Yes |
| Exactness the experts streamed from disk may give up | `exact` | `exact` | `fast` |
| Where a cached layer without exact kernels runs a missing expert | The card, through the transit room | The card, through the transit room | The card or the host, by measured paces |
| File each expert is read from, for a model served from several files | `largest` | `plan` | `smallest` |
| Kernel of a product of 2 to 8 rows over a quantised weight on a card | The mat-vec that sums each row as its one-row call | The fastest of the 2 mat-vecs and the tiled product, timed for each weight shape at its first such call | The fastest of the 2 mat-vecs and the tiled product, timed for each weight shape at its first such call |
| Queries a prompt's sparse attention takes at once on a card | As many as each query selects keys | As many as fill the card's second-level cache | As many as fill the card's second-level cache |
| Kernel of a product on a Vulkan device, by the rows of a step | The mat-vec up to the rows one dispatch carries, the integer mat-mat past them | Timed for each matrix shape at load | Timed for each matrix shape at load |

The kernel picks a card times are kept in `kernel-picks.json`, in the directory of the configuration file the server read.
Without a configuration file it goes in the user's state directory: `$XDG_STATE_HOME/loken`, else `~/.local/state/loken`, and the local data directory on a platform without a state directory.
The file holds a `format` number and an `entries` list.
Each entry names the card, its driver's version, loken's version and commit, the kernel, the shape, the pick and the times it came from.
A restart reads a pick back from the file instead of timing it again, so the same model gives the same text at `balanced` and `fast`.
Another card, driver or loken version is another entry, timed at its first use.
Deleting the file times every pick again.
The `reference` level neither reads nor writes it.
A file that cannot be read, or that holds another `format`, is ignored with one warning.

The level decides these choices alone.
The file names none of them.
A render's precision holds for the render alone.
Loading or rendering a model never changes the precision of another model's products.

A quantised checkpoint (Q4_K, Q8_0 and the like) is read as stored at every level.
Its products quantise the activation to 8 bits, as llama.cpp does.

The level does not choose these, which are the same at all 3:

| Choice | Behaviour |
|---|---|
| Prompt lookup, and a drafter attached to a model that spills | Every draft is verified by the target's own sampler. A short verify runs the decode step's numerics row by row. A wide-residual model on a card verifies a draft only in a recorded window. Where no window serves, it decodes the token plainly. |
| A prompt longer than the window | Refused with an error on every route. A cut prompt could lose its system prompt or tool instructions and still read as a plausible answer. |
| Batched serving of overlapping requests | Runs the residual stream in F16 on the cards. No level turns it off. |
| Approximate kernels (fast exp, fused attention in F16 with F32 sums) | Built into the kernels, within float rounding of their precise forms. |
| Cache of a layer that selects its tokens, on a card | Held F16. |
| Float experts of a mixture, on a card | Rebuilt in Q8_0: no card expert kernel reads F32, F16 or BF16. The load log names it. |

### Decided by loken

None of these is configured.
A key of that name in an older `config.toml` loads and is reported as no longer read.

| Decision | Where it comes from |
|---|---|
| Sampling (`temperature`, `top_p`, `top_k`, repetition penalty, stop sequences) | The request, else the model's own recommendation (the `params` layer of an Ollama manifest, the checkpoint's generation config), else the Ollama API defaults. The repetition penalty defaults to 1.0, which penalises nothing. |
| Seed | The request's, else a fresh one per request. |
| Generation length | The request's cap, else the end of the context window. |
| Context window | The request's `num_ctx`, a load request's included, else what the checkpoint declares. A quantised cache grows into it on demand. An F16 cache is sized by the placement plan. An unquantised cache longer than the cards hold keeps its pages in host memory, see [A context past the cards](#a-context-past-the-cards). A model whose cards keep some of its weights in the room the plan leaves opens the working window when no request asks for more: a larger cache would take that room. A longer prompt reloads it with a wider window. A mixture whose routed experts live in host memory with a cache of them on the cards weighs the window against the layers' other weights. Its window is then halved while a decoded token, priced with the expert slots the cache's room displaces, costs more than at the positions its prompts asked for. Its window is halved further while a card would keep fewer slots in a layer than a token routes to, beside the cache's room and a long prompt's history read-back. The experts' cache leaves both rooms free at load and takes the rest. A cache grows ahead of the steps to hold exactly the answer the request allows. When the card refuses that growth, the request does not ask for it again. A step that writes past the cache then grows it by the most of the answer's room the card holds, halving that room until it fits. |
| Card a model loads on | The fastest card that holds it, from the probe. |
| Memory each card offers | The measured free memory. The load keeps its own runtime reserve and backs off after an out-of-memory. |
| Prefill chunk | The chunk the plan kept room for, halved while the cards' free memory affords fewer rows at the bytes a row was measured to keep live, beside the prompt's cache and, for a prompt read layer by layer, its rows' residuals. A prompt is read in the same chunks whatever the free memory beyond them, so it gives the same bits run after run. Before the prompt is read, the caches give back what they hold past the request, a mixture's extra expert slots lend their memory and the model's conversation states that have a host form move to host memory, up to what that chunk needs. A model whose experts stream reads a prompt layer by layer and also asks room for the residual of every row of the prompt, so the whole prompt crosses each layer's experts once. The decode graphs an earlier request kept give their room to the prompt when, without it, the prompt crosses the experts more than once, with it fewer times, and recording the graphs took less than the copies of experts it saves over the cards' measured links. The load's warm-up measures a row. Before a forward has measured one, a row counts the F32 rows it makes in the widest layer. The plan keeps room at load for the rows at which the card's measured product rate of the model's widest projection stops rising, and for a mixture at least the rows that give each routed expert a full tile on average. A dense model keeps 1 tile when that room would move layers off the cards, unless the prompt time it saves exceeds the decode time those layers lose, over the prompts and answers measured for the model. The bytes a chunk and a span ask for are scaled by what the pool reserved above its live bytes over a pass read layer by layer in one span, against what that span's sizing estimated, for the pass with the largest estimate. A span counts as room the free blocks the pools keep after they hand back what they can. A chunk that does not fit is halved, down to 1 row. |
| Layers on cards, host threads | The placement plan, and the physical (or performance) cores. A mixture whose experts live in host memory is cut across cards of unequal speeds by their measured read, product and link rates, as far as each card's room and its cache of experts allow. The routing profile gives the cache's hits. The layers keep the memory cut without a profile, without a measured speed for every card, or when the host cannot lock every expert. |
| Experts of a mixture over several cards | A mixture that 1 card holds is weighed against spreading its experts over the cards. The plan compares both from the measured link and read speeds. It counts that the busiest card reads more than its share of the experts that a few rows route to. The faster placement is taken. |
| KV cache format | Q8 for every model whose head shape the quantised kernels serve, at `balanced` and `fast`. Full width at `reference`, for a head shape they do not cover, and for capped attention scores (Gemma2), attention sinks and gemma4. At `balanced` and `fast` the cache of attention sinks and gemma4 is F16 on a card and on the host. |
| Conversation snapshots | Each finished sequence is copied aside, a quantised cache in its packed form, so a later request on it resumes from its own KV. The count kept is bounded by the free device memory, leaving the cache its working window and the next prefill the memory it sizes its chunk from. A handed-over cache is kept in the same packed form. Before a kept snapshot is dropped for room, the work queued on the cards runs and the pools hand back their free blocks, and the room counts the blocks a pool still holds free. A copy that would not fit is not taken. |
| Batched serving | Requests that overlap on a model on cards share its batch worker. The worker takes a mixture whose experts the card holds, attention sinks, layers that read a sliding window, and a rotation stretched or over part of each head. It decodes those models without its captured decode graph. The worker runs every layer whole on one card. It reads a prompt longer than a prefill chunk alone, a chunk at a time. Its chunk is the one the serial prefill sizes from the card before the pool takes its room, and the pool leaves that chunk's memory free. A model whose layers sit on several cards, or are split across them, decodes serially. A lone request takes the path that serves it sooner: serial decode, which drafts and takes a prompt from a prefill peer, or the worker, which does neither. The time counts the prompt of the latest lone request at the path's prompt rate, then its answer at the path's decode rate. Each path is measured on the requests it decodes alone. The serial path takes every lone request until the worker has a measure. A lone request is never sent to an unmeasured worker to measure it. The worker is measured on a request alone in it from its submission, or on the last request of a burst once the others have ended. A prompt rate comes from any request that read part of its prompt. A path without a prompt rate is taken to read at the other path's rate, so the decode rates decide. A request that arrives while a lone request decodes serially moves that request into the worker at its next token. The model keeps the worker's paged pool while it serves serially, so the worker starts again at its first size. A serial prefill or a hand-over that needs more than its card has free gives that pool back, and the next worker sizes a new one. A hand-over then takes the room of the kept snapshots too. The time the arriving requests wait for that move counts against the serial path. A grammar, token rules or prompt embeddings take the model back to serial decode until the next overlap. A worker step that fails, out of card memory or otherwise, ends the requests it started with its error. The requests it did not start stay queued. On a card, a short prompt read beside others takes another kernel than read alone and rounds otherwise. A token whose top logits nearly tie can then differ. |
| Speculative decoding | A model whose layers the cards cannot hold, each card keeping its reserve, is drafted for by a smaller model in the store with the same ordinary vocabulary. A hold of card room for a drafter moves more of the target to the host, and every plain step then reads more host bytes. Room is held on the fastest card while the target is placed only when a verify is expected to commit more tokens than that growth. The expectation is the draft length's own, its prior before the pair has drafted. The hold is the whole drafter, or its layers when its experts stream. Of the candidates, the one whose hold grows the host bytes least is held. Without a hold, a drafter loads once the target is placed, whole on the fastest card that holds it, and only when that card still keeps the target's reserve beside it. The log says which drafter was considered and why it was chosen or not. The draft length is learned from measured acceptance and cycle time. On a model whose experts stream, it also counts the experts a longer draft adds that no card holds, from the routing and the measured copy and host pace. A cycle that recorded a verify window, or the drafter's step, counts its acceptance alone. The drafter's decode step is recorded where the model allows it and kept between requests while nothing it reads has moved. A drafter with a recurrent state keeps the state before each draft and returns to it, then takes in only the tokens the target kept. A model held on the cards gets no drafter. `POST /api/draft/attach` attaches one by hand. |
| Prompt lookup | The serial path drafts without a second model. When the last 2 to 4 tokens already occur in the prompt or the answer, the tokens that followed them are the draft. The target verifies every draft. The lookup runs while its rounds write tokens faster than plain steps. Both rates are measured while decoding, and the next request starts from them. A lookup that loses waits for a run of plain steps, longer after each lost trial, then is tried again. The wait ends early once the drafts that the plain steps match would have saved more than a losing round costs. It also runs on a model whose experts stream. The batch worker does not draft. |
| Suffix drafting across requests | Each answer a model writes is kept in host memory with the last prompt tokens before it, until the model unloads. A lookup also drafts from these earlier answers. Each position of an answer is found by the 2 to 4 tokens before it. A key keeps its occurrences in its newest answers, enough of them to resolve the lowest odds a drafted token is asked to have. The occurrences that match the most tokens before the draft vote on it, token by token. The draft ends where the share of its votes falls under the odds a drafted token must have. It is no longer than its match. The longer match drafts, the request's own tokens on a tie. The answers fit in the host's available memory less its headroom, the oldest given up first. They are the first thing a load or a host cache short of memory takes back. Answers the batch worker writes are kept too. |
| Resident models | As many language models stay loaded as the cards hold. When an incoming model would otherwise be pushed off the cards, the least recently used idle model is weighed against it. The choices are to unload it or to load the incoming model beside it. Unloading costs the incoming model's time on its plan in full, plus the reload of the idle model while it would have stayed loaded, weighed by the gap between its requests. An idle model with no measured gap adds no reload. Loading beside costs the incoming model's time on its plan beside it. Without a measure, the idle model is unloaded. The log gives both prices, the rates and the choice. Idle ones are also unloaded, least recently used first, while the host has no room left beyond its headroom for an incoming model. A model serving a request is never unloaded under it. When every other model is busy, the least recently used one is weighed against the incoming model. The choices are to wait for its end and unload it, to load the incoming model beside it now and run both, or to wait for its end and keep it. The last choice is offered only when the incoming model's plan beside it keeps no layer on the host. Each choice is priced as the time until the incoming request ends. The price reads the measured decode rates alone and beside another model, the load times, the answer lengths, the gap between the busy model's requests and the rates the incoming model's plans beside it and in full predict. The lowest known price wins. A plan beside it on cards no running request uses runs both at once without a measure. Without a measure otherwise, the incoming model waits and the busy one is unloaded. A wait lasts as long as a request may wait for its turn. The log gives the 3 prices and the choice. The incoming request writes its `max_tokens` when it sets one, else the mean answer of the model. A plan is told apart by the cards it uses and the weight bytes it keeps on the host. A decode rate measured on the same plan comes first. Otherwise the plan's estimate is scaled by a plan measured against its own estimate. A model whose plan keeps weights on the host or spans cards is priced again once the other models change. That happens when a keep-alive ends, when a client unloads a model, and when its next request arrives. It loads again in full when the time its expected requests save exceeds its load time. The requests are the one on its way and those its keep-alive still holds at the mean gap between its requests. The plan in full counts the card room the model and the idle models give back. A model serving a request is priced once its requests end. The log gives the load time, the gain and the choice. |
| Sleeping models | When a keep-alive ends, a language model whose files fit the host memory budget (the available memory less the host headroom, both bounded by the memory limits of the daemon's cgroups) keeps them read into host memory, locked when the system allows, and its card memory is released. The files are every part of a GGUF set with its draft head, vision projector and tokenizer files, or the shards and JSON files of a checkpoint directory. The next request loads it without reading the disk. Otherwise it is unloaded. When the host runs short for a load, for the state cache or for a model that runs, the oldest sleeping model's files are let go first, and the log names each one. That model loads from disk when it is asked for. |
| Context shift | At `balanced` and `fast`, once a conversation outgrows the window, the resident tail is kept and re-phased instead of prefilling the whole window, wherever the cache supports it (not Q4 caches, sliding-window layers or recurrent hybrids). |

### Copies of a model

| Key | Default | What it does |
|---|---|---|
| `replicas` | `1` | Copies of a model served side by side, each whole on a card of its own, so concurrent requests run in parallel. A request goes to the least busy copy, or to the one that served the last request while it is free, so a conversation keeps its cache. A model that does not fit 1 card is served once whatever this says. A copy that cannot be placed whole on its card is dropped. A reload for a wider window or another cache format brings the model back as 1 copy until its next cold load. |

### KV reuse across requests

| Key | Default | What it does |
|---|---|---|
| `kv_disk_dir` | none | Directory of the disk tier under the snapshots. Holds token blocks shared between sequences by prefix, and 1 manifest per sequence. Survives a restart. |

The next turn of a conversation keeps the rows it shares with the turn before, up to the last turn marker of the chat template:

- It reads only the answer and the new turn: a conversation of 7000 tokens reads 30 at its second turn.
- Several conversations are kept side by side, each restored when its turn comes, as long as the lease holds.
- The usage of a reply names the tokens a kept state served (`cached_tokens`), on the chat route and on the Responses route, where `previous_response_id` names the conversation.
- A prompt with no turn marker keeps what a cold read of it would have produced, in whole blocks.
- A model with recurrent layers keeps their states at the point the next turn shares.
- When the cards have no room for a copy of its attention rows beside the copy a next prompt makes of the rows it writes over, it keeps the states alone and leaves the rows in the cache: the next turn cuts them back to that point.
- Before another prompt is read over rows left in the cache, the model copies aside the rows that prompt and its answer write over, and puts them back after it.
- The rows are dropped, and the next turn reads its prompt whole, when the cards have no room for that copy or the answer writes past it.

### Prompts read by another instance

An instance with `prefill_peer` set has its long prompts read by that peer, which serves the same model.
The peer answers with its KV cache over `/api/cluster/prefill`, and this instance imports it and decodes.  
[Across machines](https://loken-ai.github.io/loken/nodes/) draws the steps.

The instance asks the peer only while handing the whole prompt over is expected to take no longer than reading the tokens its cache lacks.
Both costs are measured by the instance itself for the model it serves.
A hand-over is timed from the ask to the end of the local read after it: the peer's read, the transfer, the import and the restore.
A local read is timed from its prefills, those it reads for the peer included.
A peer never measured is asked once, then the next long prompt is read here to measure the local read.
The way that loses is measured again once the other way has run as long as the losing way's measures took since it last won.
A way that keeps losing is measured again less and less often.

2 instances may each be the prefill peer of the other.
A prompt read for a peer is read there and never handed over again.

The peer reads the prompt on its serial path, under its serial gate.
A peer whose model sits in its batch worker waits for the worker's requests to end, then takes the model out of the worker.
Requests that arrive at the peer meanwhile still enter its worker.

A model with recurrent or windowed layers hands over its whole decode state instead of rows.

The decode state holds every recurrent state, the windowed layers' rows, the global layers' rows and the logits to resume from.
It is checked against this instance's layer kinds and row geometry before it is read.

A lone request goes to the worker when the worker serves it sooner, and the worker reads its prompt itself.
A peer that reads fast makes the serial path's prompt rate high, and a long prompt then takes the serial path.

The prompt is read here when:

- the prompt adds less than 1 prefill chunk to what the cache holds
- the request carries an image, a video or audio, streamed or not
- the answer is streamed and the request names a session
- the model has recurrent or windowed layers and a layer split across the cards
- the peer cannot answer

The request to the peer carries the prompt as text and no API key.
A peer with `require_auth` on refuses it, and the prompt is read here.

A layer split across the cards gives its rows whole and takes them back share by share.
A cache cut over the cards gives its rows in the order of their positions and cuts them again over its own cards.

The rows travel as f32, about 4 times the cache's own size.

| Key | Default | What it does |
|---|---|---|
| `prefill_peer` | none | URL of the instance that reads this one's long prompts. |

### A context cut over the cards

With `context_parallel` set, the cache of each attention layer is cut into ranges of positions, 1 on each card the machine shows: the layer's own card first, then the others.

- Before its prefill, a request reserves the positions it needs, each card's room past the work of a prefill shared by the layers.
- A decode past them grows a range a working window at a time.
- A query attends to every range on the range's card, and the parts are combined on the layer's card, so a context no single card holds is served whole.

The ranges hold F16 rows.
The layers so cut run outside the recorded decode step.
The next turn of a conversation reads their cache in place.
A snapshot of them is taken only for a prefill peer, with their rows in host memory, and not when the host cannot spare them.

These layers keep their own cache: layers with a sliding window, attention sinks or indexed attention, layers sharing a cache with others, and layers split across cards.

| Key | Default | What it does |
|---|---|---|
| `context_parallel` | `false` | Cut attention layers' caches over every card. |

### A context past the cards

An unquantised cache whose cards hold less than the window keeps its pages in host memory.
At `reference` that is every such cache.
At `balanced` and `fast` it is the cache of a model whose head shape the quantised kernels do not serve.

- Each attending layer keeps on its card as many pages as the plan's room for its cache holds.
- A page is the smallest power of 2 of positions at which the key bounds of every page weigh no more than 1 page of keys and values.
- The window reaches the model's context, or the positions host memory holds at the load when that is less.
- A sequence the cards hold uses the cache as it does without the tier.
- Past the cards, every position goes to host memory and each step fetches the pages it reads.
- The first page and the newest page stay on the card.
- At `reference`, every step reads every page, a card's pages at a time, and merges the parts exactly.
- At `balanced` and `fast`, a decode step reads the pages with the highest upper bound of their scores.
- The pages fetched per step are what the host link copies in the time the card reads one layer.
- A prompt reads every page.
- The steps past the cards run outside the recorded decode step.

The tier serves a model whose layers all sit whole on cards.
A model keeps the context its cards hold when it has layers with a sliding window, attention sinks, capped scores, indexed or latent attention, a wide residual, layers sharing a cache, layers split across cards, or a cache cut over the cards.
A model with the tier keeps no conversation snapshot and decodes serially.

The load log gives the positions each layer keeps on its card and the reach in host memory, in a line that starts with `kv host tier:`.
The first step of a sequence past the cards logs the position, the slots, the page and the copies a step makes.

### One directory for each disk cache

`kv_disk_dir` and `state_cache_dir` are separate keys because the caches ask different things of their disk.

The KV disk tier writes blocks of 256 tokens, shared between sequences by prefix.
It writes and reads at the speed of its disk and measures nothing.

The decode-state cache writes whole decode states, far larger than a block.
It measures the write speed, the cost per file and the restore time of its disk.
It writes a state only when the disk can drain it within the prefill time of the prompt it came from.
It restores a state only when reading it costs less than prefilling the tokens it covers.
It sizes its files from the cost per file.

A machine with a fast disk and a large one can put each cache on the disk that suits it, the KV tier on the fast disk and the states on the large one.
Both keys unset keep nothing on disk.

### Decode-state cache (DeepSeek V4.1 and recurrent hybrids)

The cache lives in host memory for the life of the process, or on disk when `state_cache_dir` is set.

A DeepSeek V4.1 prompt costs 1 pass over the routed experts the cards do not keep, read from the file's mapping.

The cache stores the model's decode state after a prompt and after each finished turn.
A later prompt that begins with the same tokens restores a stored state and prefills only the rest:

```mermaid
flowchart TD
  P(["Prompt arrives"]) --> L[Longest stored state<br/>the prompt extends]
  L -->|found| R{Reading it cheaper<br/>than its prefill?}
  L -->|none| F[Prefill the whole prompt]
  R -->|yes| S[Restore the state]
  R -->|no| N[Next shorter stored state]
  N -->|found| R
  N -->|none left| F
  S -->|unreadable or does not match| N
  S --> U{Covers the whole prompt,<br/>with its logits?}
  U -->|yes| Y(["Answer from the restored state"])
  U -->|no| T[Prefill the rest]
  F --> K[Keep the states the prefill<br/>passes and the one it ends in]
  T --> K
  K --> W{On disk: the queue drains<br/>within the prefill time?}
  W -->|yes| Q(["Queue the write"])
  W -->|no| X(["Skip it, log a line"])
```

A state whose read costs more than the prefill of its tokens is passed over for the next shorter one, with a log line.

A prompt read layer by layer keeps only the state it ends in.
The prefill copies a state's rows.
A thread of its own encodes and writes them while the answer is generated.

Every file a cache keeps on disk (the state cache, the KV disk tier, the expert routing profile) has the same format:

- A 20-byte header names the kind of file and its version, then comes a binary body.
- A body is stored compressed when that makes it clearly smaller, and read back whole.
  A store in memory is never compressed.
- A file of another kind, another version or cut short is refused, and the cache rebuilds what it lost.
- Files hold no text and are not encrypted.
- A manifest of the KV disk tier holds the token ids of its sequence.
  A file of the state cache holds none.

The same keys open the same store for a generic-route model that carries a recurrent state beside its KV (a convolution, state-space or delta-rule mixer interleaved with attention).

The recurrent state cannot be cut back to a shorter prefix, so trimming never reuses an earlier prompt and every turn re-prefills.
With the store open, a hybrid restores and keeps states on the same path as DeepSeek V4.1.
It keeps no state after a finished turn.

A dense model keeps its disk tier (`kv_disk_dir`) and is unchanged.

In memory, states are kept as the KV snapshots are: never written, gone with the process.

On disk, the files hold state derived from prompts: KV tensors, hidden rows of the filling compression group and compressed token-class ids.

The state cache's files hold no text and no token ids, and names and keys are hashes.
The state is as private as the prompt it came from.

Keep the directory where the prompts could live, and leave the key unset where nothing about an exchange may reach the disk.

| Key | Default | What it does |
|---|---|---|
| `state_cache_dir` | none | Directory of the cache. None keeps it in host memory. |

The cache works out these quantities from what the model, the disk and the engine report, and logs when they change:

| Quantity | Derived from |
|---|---|
| Block size | The bytes a token adds to the blocks, the model's granule, and the directory's per-file cost and write throughput. These are measured once on the directory with synced probe files and kept, so a restart finds the chain it wrote. |
| Spacing of kept states | The measured write throughput, the size of a manifest and the measured prefill time per token. A state is kept no closer than the disk can finish writing it within the prefill of the tokens in between. Until both are measured, the spacing is the prefill's own chunk. It is a multiple of the block size and of the chunk. |
| Whether to restore | A stored state is read only while its measured read-and-decode cost per byte, times its bytes, is below the measured prefill time of the tokens it covers. It is tried while either is unmeasured. |
| Writes | 1 at a time. A write to the directory queues behind earlier ones only while the disk drains the queue within the prefill time of the prompt that produced the state. Otherwise it is skipped with a log line. A cache in host memory keeps every state. |

A DeepSeek V4.1 state is a manifest and blocks, as a hybrid's is:

- The manifest holds each latent layer's token count and window of key rows, and the part of each band layer's state past the last whole block.
- Blocks hold the band layers' compressed rows and index keys, once per shared prefix.
- Rows are written as the codes of the fp8 or fp4 grid they lie on, and as f32 where a value is off it, so a restore returns the stored bits.

A GLM-5.3 or Mistral Large 4 state is a manifest and blocks too:

- Blocks hold each latent layer's latent rows and indexer keys for 1 block size of tokens, once per shared prefix.
- The manifest holds each latent layer's token count and its rows past the last whole block.
- A layer that attends over the latent rows of an earlier layer stores none of them.
  A restore gives it the rows of that layer.
- A state whose blocks do not fit the room of the store or of the host is not stored.

The rest of the prompt is prefilled in chunks onto the restored state, and the states the prefill passes are kept.
A prompt kept whole in host memory with its logits is answered from them, with nothing to prefill.

A pass over a few 100 tokens still routes to nearly every expert of every layer, so it reads about as many expert bytes as a whole prompt.

The batch worker and the serial path use the cache.  
A pipelined model does not, because half of its state is on the tail node.

A state is keyed by the model files (length, modification time and header), so a different file starts from nothing.
A damaged, truncated or foreign file is ignored with a log line.

For a recurrent hybrid, a stored state is a manifest and blocks:

- The manifest holds every recurrent mixer's state, every windowed layer's resident rows and the global layers' rows past the last whole block.
  Its size depends on the model, not on the prompt.
- Blocks hold the global layers' rows for 1 block size of tokens (derived, see above), once per shared prefix.
  A block is stored as f16 where every value is exactly an f16, and as f32 otherwise, so a restore returns the stored bits.
- States are kept at the derived spacing of kept states, and at the end of every prompt of at least 1 block.
- A state is keyed by the file, the KV cache format, the layer kinds, the row geometry and which layers run on a card, so another placement or KV format starts from nothing.

A restore removes the prefill of the covered tokens: the recurrent state and the global KV are read from disk instead of recomputed.
The gain grows with the covered length and with how slow a prefill is on the machine and placement in use.

The read speed of the cache directory against the state size bounds the gain.

A restore from disk leaves at least 1 token to prefill, to produce the logits.
A model with a draft head leaves 2.

### Streamed mixtures (DeepSeek V4.1)

The `fidelity` level decides both choices of a model whose routed experts stream from disk.
The file names neither.

At `reference` and `balanced`, the output is identical to the full model, the same tokens whichever experts the cards hold, because a routed expert on a card gives the bits the host gives.

At `fast`, the output differs from the exact one by at most 3 times the model's own run-to-run noise, the divergence between its exact runs on the card's kernels and on the host's.
The host run prefills the bundled text.
The card run decodes the same tokens 1 at a time, through the mixers a card keeps.

For a model whose manifest names further files of its checkpoint, the level also chooses the file each routed expert is read from, see [Mixture variants](MODELS.md#mixture-variants).

The engine settles how far `fast` gives up exact routing.
A load that finds the measure in the cache applies it at once.
Otherwise the load ends with exact routing, and the calibration runs between requests:

```mermaid
flowchart TD
  A(["Load a mixture whose<br/>experts stream from disk"]) --> B{fidelity is fast?}
  B -->|no| E1(["Exact routing"])
  B -->|yes| K{A cached measure<br/>covers the load?}
  K -->|yes| H
  K -->|no| C{A card keeps the mixers,<br/>tokenizer in the file?}
  C -->|no| E2(["Exact routing"])
  C -->|yes| R(["Serve with exact routing"]) --> D[Between requests: prefill the bundled text on the host,<br/>decode it on the card: the noise]
  D -->|calibration fails, warning| E3
  D --> G[Run the text under<br/>each candidate]
  G --> H{A candidate within<br/>3 times the noise?}
  H -->|no| E3(["Exact routing"])
  H -->|yes| I(["Apply the one that saves<br/>the most disk reads"])
```

The bundled text runs teacher-forced.
It mixes code and prose, the kinds the quality harness scores.
A candidate fits when its divergence over the text and over each half of it stays within the budget.
With no card that keeps the mixers, `fast` runs exact and says why in the log.
When no candidate fits the budget, routing stays exact and the log says so.

The candidates derive from `K`, the number of experts a token routes to.
Each candidate either keeps the `K-1` or `K-2` heaviest experts, or replaces a light expert that is not in memory when its weight share is under `0.5/K`, `0.75/K` or `1/K`.
A replaced expert gives its slot to the best ranked expert in memory beyond the choice.

An expert is in memory when a card keeps it or the host tier keeps it.
The calibration counts the experts the tiers keep when the load ends.
In service, the router reads what the tiers keep at each forward, so the trade follows the tiers.
The read-ahead of the next layer's experts guesses with the same choice, so it reads no expert the trade replaces.

The measured table and the noise are cached per model file, bundled text and count of experts in memory, under `loken/` in the user cache directory.
A later load reuses the measure of the largest count not above its own, without a time limit.
The tiers start from the hottest experts, so a measure with fewer in memory replaced at least the experts the router replaces now.
A load measures only when no cached measure covers its count, as at the first load of a file.

The calibration runs while the server handles no request, 1 run of the text at a time.
A run is the exact prefill, the decode of the noise or 1 candidate.
A request that arrives during a run waits for the end of that run, and the decode of the noise gives way at its next token.
Each run drops the KV it wrote, so the next prompt is prefilled whole.
Until the last run ends, routing stays exact, and every answer is the exact one.
Each run keeps its result in the cache, and a later load resumes the calibration where it stopped.
The truncation applies from the request after the last run.
A preload, a request with an empty prompt, lets the calibration run before the first prompt arrives.

The routed experts of a wide-residual model stay in the file's mapping, read as routing asks for them.
The card tier keeps the busiest of them on a card when the card measures faster than the host.
A mixture of another family keeps its experts in the cache below.

### Expert cache of a mixture held in the file's mapping

A mixture too large for the cards keeps its routed experts in the file's mapping.  
The load sizes the cache on each layer's card.

| Quantity | Derived from |
|---|---|
| Experts a layer's cache holds | The budget the plan gave the card, less what the load took of it, the room for copies and the working memory of a chunk, divided by the bytes of 1 more expert in every layer the card holds. When the budget covers every expert of every layer, they are all on the card and the layers run as loaded ones, with no cache. |
| Which card holds which layers | Cards on equal links are cut in proportion to their room beside the output head. On unequal links, read from the driver as the generation and width of each card's PCIe link, the slower card holds the layers it can hold whole, every expert on the card, and the card on the fastest link takes the rest. |
| Where a missing expert runs | On the card, copied into a transit room and run with the cached ones, or on the host. The split is the one at which both finish together, from the time a copy and a host computation have each taken on the layer. Below `fast`, a layer whose formats the exact kernels do not serve (next row) takes no split: every missing expert runs on the card through the transit room, in several rounds when the misses outnumber the room. The room holds at least a token's pairs. Each routed pair leaves a row of its own, and a row's pairs are summed in the router's order. When the copies of a recorded token cannot land within the bound their measured pace sets, the host computes them, the log warns, and that token's output may differ in its last bits. A transited expert hotter than the coldest slot not in use stays in that slot. |
| Whether a layer's output stays the same bits whatever the cache holds | Yes when the gate, up and down stacks are each in `Q2_K`, `Q3_K`, `Q4_K`, `Q6_K`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `Q2_0`, `Q5_0`, `Q5_1` or `Q8_0`. A row in `Q2_K`, `Q3_K`, `Q4_K`, `Q6_K` or `IQ4_XS` is then whole blocks of 256 values, and a row in the others whole runs of 32 values. A pair then takes the same integer sums and float steps in a slot, in the transit room and on the host, and the pairs of a row are summed in the router's order. A layer in another format runs every pair through the card's own kernels below `fast`, as the row above says, and its output is the same bits too. At `fast` its missing experts are split by paces, and a pair's bits follow where it runs. |
| Whether the next layer's experts are copied early | After a layer's request, the experts the next layer found missing on its last token are queued into the transit buffer that layer will use. The layer finds them there, keeps their places, and copies only the others. A layer queues them when the share of the guess that proved missing, measured over the layer's tokens, is above `1 - lead / copies`. The lead is the measured time from the copy stream going free to the next layer's request. The copies are the guess's size times the measured copy time of 1 expert. The counters, the break-even and the experts fetched and used are in the tier worker's log. |
| Which expert a slot holds | Counts of each expert's use, scaled down every few tens of tokens through a layer, so the cache follows the text in hand. A missing expert replaces the coldest slot not in use only when its count is higher by a margin. |
| Uses before a slot takes an expert | The uses that repay an upload: the measured time of a slot copy over the measured host time of 1 expert, rounded up. A bias learned from evictions is added. An expert that left its slot with fewer uses than that raises it, and one that repaid it lowers it. The count never falls below the floor the cache already had. The layer samples and the tier worker's log give it. |
| Bytes page-locked for copies to the cards | 3 quarters of the memory the kernel still has free, within the cap of the process's control group. The page cache counts as free. |
| Experts locked in host memory per layer, when the layers do not fit whole | Starts at the page-locked bytes above. At a request's end it grows by 1 expert in every layer while the host has the room for it and the kernel's memory stall time did not rise with the last growth. It falls back 1 step when the stalls rose. The log gives each move. |
| Whether the experts the next layer is expected to miss are read from the disk ahead | Only when experts are locked in host memory per layer. A controller times the tokens between the card's first and last cached layer, tries the reads for 1 window, and keeps them only when the tokens ran faster by more than the noise. |
| Reader threads for those reads | The smallest count that reaches the device's read rate, from a probe of direct reads at load. The experts a token routes to when the probe cannot run. |
| Pages of an expert the host read and the card did not take | Dropped from the page cache after the request while the kernel reports tasks waiting for memory. Kept otherwise, for the next use. Experts locked in host memory keep theirs. |
| How long a recorded token waits on the host | 64 times the longest request the card's tier worker has answered, or the longest a layer's widest request takes at the measured paces of a host product and a copy. A request left unanswered that long while the worker does not move releases the card, logs the layer and the worker's step at error level, and fails the request. The layers serve again once the worker answers. |
| How a prompt reads a cached layer's experts | Through the expert-batched kernels, when its rows route to at least as many pairs as the layer has experts and those kernels read the layer's formats. The batch's shape alone decides. The kernels read each expert where the card holds it. Only the experts the rows route to and the card misses are copied, into the room of a wide batch, once per prompt read layer by layer. A smaller batch goes through the cache as the rows of a verify do. |
| Extra slots a prefill lends | On each card, the layers whose extra slots hold the least heat lend them first, until the card holds the prefill's chunk and the room of a wide batch. The other layers keep their slots, and the prompt reads their experts in place. Every lent slot comes back as the prefill ends, within what the card keeps free for the decode. |
| Width of the room of a wide batch | The most experts a layer of the card can miss: those no slot holds. A layer that lends its slots can miss more. A batch that misses more experts than the room holds makes the room as wide as the layer's whole stacks, and the log says so. |
| Host memory admitted for a spill | The bytes the process owns. Pages viewed in place from the mapping are not counted. The log gives the bytes read from the mapping, with a warning when they exceed the host's memory. |

### Files, moderation and URLs

| Key | Default | What it does |
|---|---|---|
| `files_dir` | `files` in the data directory | Where `/v1/files` keeps uploads, batch inputs and batch outputs. |
| `moderation_model` | none | The classifier `/v1/moderations` asks, by tag. Recognised by name: Llama Guard, Shieldstral, ShieldGemma, Granite Guardian and gpt-oss Safeguard. Without it, the endpoint answers 501. |
| `public_url` | request `Host` | The origin clients reach this server at, used in the URLs it hands out, such as image files answered as `url`. Set it behind a proxy. |

### Media input

Every chat route holds a request to caps before its media reach the model.
The caps follow the decoder's allocation budget: a request past 1 is answered 400 naming the cap and the value it carried.

| Key | Default | What it does |
|---|---|---|
| `image_fetch_hosts` | none | Hosts, or `host:port` pairs, an image given by URL on the Messages API or `/v1/embeddings` is fetched from. Redirects are followed only to them. A failed connection, a server error or a cut body is asked once more. Empty fetches nothing. |

## `[energy]`

| Key | Default | What it does |
|---|---|---|
| `carbon_intensity` | `50` | Grid intensity in gCO2eq per kWh, for the CO2 estimate. |

## `[cluster]`

Without this table, the node runs alone and routes no request to a peer.  
`prefill_peer`, under `[inference]`, works without it.  
See [CLUSTER.md](CLUSTER.md) for the model.

| Key | Default | What it does |
|---|---|---|
| `name` | `"default"` | Cluster name. Nodes announcing another name are ignored. |
| `node_id` | hostname | How this node calls itself. |
| `advertise` | empty | The URL peers reach this node at. Empty advertises `http://<node_id>:<port>`. |
| `join` | `[]` | Seed URLs of peers. Discovery adds to the list. A node routes and plans only when this list is not empty. |
| `gossip_interval_ms` | `1000` | How often peers exchange state. |
| `min_speedup` | `1.15` | Predicted speedup below which a request is not handed over. |
| `secret` | unset | The secret every node of the cluster holds. Nodes sign their cluster traffic with it, encrypt their peer calls and pipeline wires with it, and refuse traffic not signed by it. A node behind NAT needs it to join, see [Behind NAT](CLUSTER.md#behind-nat). A file holding it that others can read stops the start: run `chmod 600` on it. |

Without `secret`, the node logs at start that its cluster is not authenticated.

## Command line and environment

| Setting | Default | What it does |
|---|---|---|
| `LOKEN_API_KEY` | unset | Read by `loken launch`: the key handed to the agent when the daemon requires one. |
| `OLLAMA_KEEP_ALIVE` | unset | The keep-alive of a loaded model, 5 minutes when unset. A bare number is minutes. |
| `HF_TOKEN` | unset | Sent when a pull fetches from Hugging Face. |

The options of `lokend serve` are in [Building](BUILDING.md#daemon-options).
`--backends` names the backends to compute on: `cuda`, `rocm`, `vulkan`, `opencl` and `cpu`.

## Build features

| Feature | Default | What it adds |
|---|---|---|
| `cuda`, `opencl` | on | The device backends. |
| `rocm` | off | AMD cards through HIP. Alone with `--no-default-features --features rocm,cpu`, or beside `cuda` with `--features cuda,rocm`, where 1 binary drives both vendors' cards. |
| `image`, `audio`, `video`, `midi`, or `media` for all | on | The generative-media families and their routes. |
| `vulkan` | off | Decoder layers on Vulkan GPUs that no other runtime of the build drives, a mixture's experts included. A build with `vulkan` and without `cuda` and `rocm` drives every GPU. See [Building](BUILDING.md#vulkan-cards). |
| `metrics` | off | `GET /metrics` in OpenMetrics, behind the same authentication as every other route. |
| `cpu` | off | Language models on the host only. |
