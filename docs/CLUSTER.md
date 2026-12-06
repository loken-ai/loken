# Cluster internals

To set up 2 machines, read [Run 2 machines](https://loken-ai.github.io/loken/cluster/).  
[Status](STATUS.md#the-cluster) says what has been measured.  
[Across machines](https://loken-ai.github.io/loken/nodes/) follows a request and a cut step by step.

## Principle

The cluster measures what it needs.
A node times its own layers and its own completed requests, and publishes them.

Every link is priced by the round trip of the state poll.
The wire of a cut pipeline is timed by probes of its own, see [Boundary forms](#boundary-forms).
No operator gives a speed, a bandwidth or a topology.

Any node accepts any request.
A node without the weights forwards it.

![A request enters at node B, which forwards it once to node A that holds the weights](img/cluster-topology.svg)

A forwarded request is the original HTTP request.  
The response is the stream the peer sends, relayed unchanged.

## The `[cluster]` keys

Without a `[cluster]` section no cluster path runs.

| Key | Default | Effect |
|---|---|---|
| `name` | `"default"` | Cluster name. A node ignores announcements that carry another name. |
| `node_id` | the hostname | How the node names itself to its peers. Without a hostname file or `COMPUTERNAME`, `node`. |
| `advertise` | empty | The URL peers reach this node at. Empty advertises `http://<node_id>:<port>`. |
| `join` | `[]` | Seed URLs of peers. Discovery adds to the list. A node routes and plans only when `join` is not empty. |
| `gossip_interval_ms` | `1000` | Period of the state poll and of the multicast announcement. |
| `min_speedup` | `1.15` | A request moves to a peer only when the peer's predicted completion is this many times faster. |
| `secret` | unset | The secret every node of the cluster holds. See [Authentication](#authentication) and [Encryption](#encryption). |

## Authentication

A cluster with a secret signs all its traffic with it.
A node without the secret is refused.
A node with a secret sends and accepts no unsigned cluster traffic.

| Traffic | Proof | Refused |
|---|---|---|
| Announcement | 2 fields after `endpoint`: the time in milliseconds and an HMAC-SHA256 of the datagram up to that time | A missing or wrong tag. A time more than one `gossip_interval_ms` from the receiver's clock. A time not later than the last announcement of the same `node_id`. |
| Peer HTTP call | The [encrypted link](#encryption), then the header `x-loken-cluster-auth`: the time in milliseconds, a random nonce and an HMAC-SHA256 of the method, the path, the `x-loken-forwarded` value, the SHA-256 of the body, the time and the nonce | `426` for a call in clear. `401` for a missing or wrong header, a time more than one `gossip_interval_ms` from the receiver's clock, or a nonce already accepted within that window. |
| Pipeline wire | The [encrypted link](#encryption), before any frame | The link is closed. A segment then waits for the next connection. |

A peer call is a request to a route between nodes, or a request that carries `x-loken-forwarded`.
`GET /api/cluster/peers` and the other routes stay as they are.

Each kind of traffic has its own key.
A key is the SHA-256 of its purpose, the cluster name and the secret.
The secret itself never crosses the network and is never logged.

The nodes need clocks that agree within one `gossip_interval_ms`.
The first signed message refused for its time logs the offset once.

| Configuration | Behaviour |
|---|---|
| `secret` in a file that others can read | The node does not start and asks for `chmod 600`. |
| An empty secret | The node does not start. |
| No secret | The node discovers its peers and shows them, in clear, and logs a warning at start. It hands no request to a peer, sends no `Authorization` or `x-api-key` header to one, and copies no model from one. |

A relayed request carries the client's `Authorization` and `x-api-key` headers only on a sealed call of a cluster with a secret.

## Encryption

A cluster with a secret encrypts every peer call and every pipeline wire.
The key of the link comes from the secret, and nothing else is configured.

| Part | Behaviour |
|---|---|
| Construction | The pattern `Noise_NNpsk0_25519_ChaChaPoly_BLAKE2s` of the Noise Protocol Framework, revision 34. |
| Pre-shared key | The SHA-256 of `loken cluster link`, the cluster name and the secret. |
| Handshake | Each side sends 1 message with a fresh X25519 key. The pre-shared key and the agreement of both keys derive the keys of the link. The first message carries the sender's clock, sealed. |
| Messages | ChaCha20-Poly1305, with a key and a counter for each direction. A message is at most 65535 bytes, behind a 2-byte length. |
| Peer calls | HTTP/2 on a link to the HTTP port of the peer. A node keeps 1 link per peer and sends every call on it. |
| Pipeline wire | The frames travel on a link to the wire port of the next segment. |
| Announcements | Signed as before, and sent in clear. |

A link opens with the 8 bytes `LOKENLK1` and 1 byte that names what it carries.
The HTTP port reads them to tell a link from the request of a client.
The request of a client reaches the API as before.

| Refused | What the nodes log or answer |
|---|---|
| A peer call in clear to a node with a secret | `426`: the call was sent in clear, and the calling node runs a version without the link. The called node logs it once as a warning. |
| A link of another secret | The node that opened it logs that the peer holds another cluster secret. |
| A call to a node without the link | The calling node logs that the peer answered in clear HTTP. |
| A wire opened in clear | The segment logs that the peer opened the link in clear, closes it and waits for the next connection. |
| A message changed on the way | Its tag does not match, and the link is closed. |
| A first message dated more than one `gossip_interval_ms` from the receiver's clock | The receiver refuses the link. |
| A first message whose X25519 key opened a link within one `gossip_interval_ms` | The receiver refuses the link, since the message was recorded and replayed. |
| A link to the HTTP port whose opener sends nothing for one `gossip_interval_ms` | The receiver closes it. |

A tool that polls `/api/cluster/state` in clear gets `426` from a node with a secret.

## Behind NAT

A node that its peers cannot reach still joins the cluster.
It needs the cluster secret and a reachable peer in `join`.

1. The node polls each peer, as every node does.
   The report of a peer lists the nodes that peer polls, in its round trips.
2. The node asks a peer that does not list it to reach it, on `POST /api/cluster/reach`, at its `advertise` endpoint.
3. The peer opens a link to that endpoint and asks `/api/cluster/state` within one `gossip_interval_ms`.
   The `node_id` of the answer must be the node's.
4. A peer that reaches the node polls it from then on.
5. A peer that cannot answers `reachable: false`.
   The node then opens a tunnel: a link from the node to the HTTP port of the peer.
6. On the tunnel, the peer sends its calls to the node, and the node serves them with its own API.
   The peer sends every call for the host and port of the node's endpoint on the tunnel: its polls, the requests it forwards and the calls of a cut.
7. A tunnel that closes opens again after the next poll that does not list the node.

| Case | Behaviour |
|---|---|
| No secret | No reach check and no tunnel. |
| Several peers | Each peer in the node's `join` that cannot reach it gets a tunnel of its own. A peer that the node does not poll does not reach it. |
| A pipeline segment behind NAT | The wire to it is not opened: the head connects to the wire port of the next segment. The head logs `pipeline not formed` and serves alone. |

## Routes

Routes under `/api/cluster` sit behind the same authentication as every other route.
Peers send no key, so a node with `require_auth` on refuses their polls.

A node with a secret and without `require_auth` answers another machine on the peer calls of [Authentication](#authentication) and on the health probes only.
A peer call must then arrive on the encrypted link and carry a valid signature.
Any other request from another machine answers `403`.
The address of the connection, or the encrypted link it arrived on, says whether it comes from another machine.
Clients on other machines need `require_auth` and `api_keys`.

| Route | Request | Answer |
|---|---|---|
| `GET /api/cluster/state` | none | What this node publishes: `node_id`, `models` resident, `serves` (what it could load), `load`, `busy`, `lanes`, `devices`, `cards` (bytes each card admits whole), measured rates, `prefix_blocks`, the cost of a layer per model, the bytes its cards carry per model, the round trips it timed to its peers, the tokens of the sequence its resident cache holds per model, and how many of them a kept copy brings back. |
| `GET /api/cluster/peers` | none | `clustered` and `peers`. Each peer has `node_id`, `endpoint`, `alive`, `phi`, `rtt_ms`, `is_self` and `state`. |
| `POST /api/cluster/prefix` | `model`, `prompt` | `cached_tokens`: how many tokens of the prompt this node holds, in its resident cache or in a conversation state it keeps. `resident_shared_tokens`: how many tokens the prompt shares with the sequence its resident cache holds. A model that is not resident answers 0 for both. |
| `POST /api/cluster/reach` | `node_id`, `endpoint` | `reachable`: whether this node reached that node at that endpoint within one `gossip_interval_ms`. A node reached is polled from then on. A node without a secret answers `400`. See [Behind NAT](#behind-nat). |
| `POST /api/cluster/measure` | `model` | `card_ms`, `host_ms`, `card_bytes`: what a layer of the model costs on this node. A head that plans the cut of a dense model asks it of a peer that has no cost for the model yet. |
| `POST /api/cluster/prefill` | `model`, `prompt` | `application/octet-stream`: the KV cache after reading the prompt, which the asking node imports and decodes from. A node whose `Accept` names `application/vnd.loken.prefill-stream` gets lines of JSON instead: `done` and `total` as the reading goes, then `handover` with the byte length of the KV cache that follows. A failed reading sends `error`. |
| `POST /api/cluster/manifest` | `model` | The manifest of an Ollama model this node lists. A model it does not list answers `404`. |
| `GET /api/cluster/blobs/{digest}` | an optional `Range` | The bytes of a blob that a listed model's manifest names. A `Range` answers `206` with the bytes asked for. A digest that is not `sha256:` and 64 hex digits, or that no listed manifest names, answers `404`. |
| `POST /api/pipeline/tail` | `model`, `from`, `to`, `next`, `context` | `port`: the wire port. The node serves layers `[from, to)` and relays to `next`, a `host:port`, unless it holds the last segment. |

`state`, `reach`, `prefix`, `measure`, `prefill`, `manifest`, `blobs` and `pipeline/tail` are calls between nodes.  
With a cluster secret, they answer `426` to a call in clear and `401` to a call without its signature, see [Authentication](#authentication).  
`GET /api/tags` lists the models of the peers beside the local ones, each under `node`.

## Discovery and membership

| Part | Behaviour |
|---|---|
| Announcement | A UDP datagram to the multicast group `239.255.42.99`, port `41999`, carrying `cluster`, `node_id` and `endpoint`. |
| Ignored | An announcement with another `cluster`, one with this node's own `node_id`, and a malformed datagram. With a secret, an announcement it did not sign. |
| Peer book | The union of the `join` seeds and the announced endpoints, without duplicates. A peer that moves is the same `node_id` at a new endpoint. |
| No multicast | A bind failure logs `cluster: no multicast discovery (...); seeds only` once. The seeds still work. |
| State poll | Every `gossip_interval_ms`, a node polls `GET /api/cluster/state` of each known endpoint. The poll times the round trip. A failed poll is a debug line. |
| Failure detector | A phi-accrual detector learns each node's interval between answers. A silent node is evicted when its suspicion passes the threshold. A node that paused and resumed is not. |
| Self | A node ignores its own `node_id` in a poll. |

## Routing a request

A node decides in this order.  
A verdict that keeps the request logs `cluster: serving locally: <reason>`.

```mermaid
flowchart TD
  A(["Request arrives"]) --> B{join empty, or<br/>forwarded marker?}
  B -->|yes| L1(["Serve locally"])
  B -->|no| D{Batch priority:<br/>it yields?}
  D -->|yes, a peer can serve| F(["Forward to the<br/>nearest alive peer"])
  D -->|yes, no peer,<br/>conversation resident| X(["Answer 409"])
  D -->|no, or no peer| E{No local rate yet<br/>and can serve?}
  E -->|yes| L2(["Serve locally"])
  E -->|no| G[Estimate completion for every<br/>candidate, failed peers out]
  G --> H{Best peer beats local by<br/>min_speedup, or no local option?}
  H -->|no| L3(["Serve locally"])
  H -->|yes| P[Forward to the best peer]
  P -->|answers| Z(["Stream relayed"])
  P -->|fails before it answers| L3
```

1. `join` is empty: serve locally, `single node`.
2. The request carries the forwarded marker: serve locally, `already forwarded once - a second hop would risk a loop`.
   A request moves at most once.
3. A request that yields (batch priority) goes to the nearest alive peer that can serve it.
   With no peer and a conversation resident, the node answers `409`.
   With no peer and no conversation resident, the request goes on to step 4.
4. A node that has no measured rate for the model, and can serve it, serves it first, `no local price for this model yet`.
5. Every candidate gets a predicted completion time, round trip included.
   The inputs are the rates the node measured for that model, its load and lanes, the prefix tokens it reports on `/api/cluster/prefix`, and the cost of loading the model when it is not resident.
   The deciding node answers for itself as its peers do.
   A node's resident cache holds the sequence of one conversation.
   A request that shares fewer tokens with that sequence writes over the rest of its rows.
   A request that resumes another kept state shares only the tokens both begin with.
   A kept copy of that sequence brings back the rows it holds.
   The estimate adds the time that node takes to read the other rows again, at its prefill rate.
   While a node serves a request, it answers from what its last request left in its caches.
   A node that answers without `resident_shared_tokens` is priced as sharing its `cached_tokens` with that sequence.
   A node that does not answer on `/api/cluster/prefix` before the deadline is charged nothing for it.
6. The lowest estimate wins.
   A peer that failed a hand-over is out for 10 gossip intervals.
7. The best peer must beat the local estimate by `min_speedup`, unless this node cannot serve the model at all.

## A peer that drops out

A peer that stops before the client has the whole answer leaves the request to the node that forwarded it.

| Answer | The peer stops | The forwarding node |
|---|---|---|
| Any | before the head of its answer | serves the request itself, as for any failed hand-over |
| Whole, on a text route | before the end of its body | reads the answer whole before passing it on, so it serves the request itself |
| OpenAI chat stream | mid-answer | continues the answer itself |
| OpenAI chat stream with a tool call or several choices | mid-answer | appends the closing chunk |
| Any other stream | mid-answer | appends the closing chunk of the API format |

A node serves the request itself only where it can serve the model.
A node that cannot answers as it would outside a cluster.

The continuation of an OpenAI chat stream works this way:

- The node keeps the text of the complete events it passed on.
- It sends the original request to its own API with that text as the final assistant message and `continue_final_message` set.
- The request carries the forwarded marker and is signed, so the node serves it without routing it.
- The cap on the answer's tokens is lowered by the content pieces already passed on.
- The continuation's opening chunk, which carries the role alone, is dropped.
- The continuation's chunks carry the `id` and `created` of the relayed answer, so the client reads one answer.
- The first text of the continuation is written as the tokenizer writes it after the text so far.
- A continuation that is refused or stops ends the stream with the closing chunk.
- A usage chunk, when the request asks for one, counts the continuation's request alone.

At temperature 0, the client reads the text the forwarding node gives alone.

## A prompt read by another instance

An instance with `prefill_peer` set, under `[inference]`, asks that peer to read its long prompts on `/api/cluster/prefill`.
It imports the KV cache or the decode state the peer answers, and decodes from it.
The key needs no `[cluster]` table.
The routing above plays no part.
[Configuration](CONFIGURATION.md#prompts-read-by-another-instance) says when a prompt is handed over and when it is read here.

## Copying a model from a peer

A pull of an Ollama model asks the peers before the registry.
So does a swap to a model the node lacks, and a create from a base the node lacks.

| Step | Behaviour |
|---|---|
| Holders | The live peers whose `serves` lists the model. The peer with the shortest measured round trip comes first. A peer without a measured round trip comes after, in the order of `/api/cluster/peers`. |
| Manifest | The node asks the holder for the manifest on `/api/cluster/manifest`. |
| Blobs | Each blob the node lacks comes from `/api/cluster/blobs/{digest}` into `<blob>.partial` in the store. |
| Cut | A blob comes the way [a pull](MODELS.md#pull-a-selection) brings a file: spans over several connections, resumed after a cut, a stall or a slow connection. A partial file left by an earlier pull is resumed the same way. A source that ignores the `Range` sends the whole blob again. |
| Shared | 1 download runs per blob. A copy or a pull of a blob under download joins it. |
| Digest | The sha256 of the partial file must equal the digest. A match renames it under the digest. A mismatch deletes it and fetches the blob once more. A second mismatch fails the copy from that peer. |
| Manifest written | Once every blob is in, the node writes the manifest, and the model is listed. |
| Failover | A failed copy moves to the next holder, which resumes a partial file left by the last one. With no holder left, the pull goes to the registry. |

A peer serves only the blobs that the manifest of a model it lists names.
The digest names the file, so no request reaches a path outside the store.
A pull from the registry writes and resumes blobs the same way.
A Hugging Face model is not copied from a peer.

## Planning a cut

At load, a clustered node measures itself and plans the split.
The node that loads the model becomes the head.

```mermaid
sequenceDiagram
  participant H as Head
  participant P as Peers
  participant T1 as First tail
  participant T2 as Last tail
  Note over H: Times a layer<br/>on cards and on host
  H->>P: POST /api/cluster/measure
  Note over P: Dense model,<br/>no figures yet
  P-->>H: Figures, in the state poll
  Note over H: Plans runs of layers.<br/>A split pays: starts the tails
  H->>T2: POST /api/pipeline/tail, last segment first
  Note over T2: Reloads its layers<br/>from its own file
  T2-->>H: Wire port
  H->>T1: POST /api/pipeline/tail, next is the last tail
  T1-->>H: Wire port
  H->>T1: Connect, boundary frames on the wire
```

1. The head times a layer on its cards (`layer_ms`), the cost of a layer on its host (`miss_ms`), and the bytes its cards can carry for the model.
2. Every node publishes these figures in `/api/cluster/state`.
   For a dense model, the head asks a peer that lacks them on `/api/cluster/measure`.
3. The head collects the profiles of the alive nodes that have a cost for the model, and the measured round trips between nodes.
4. The planner picks which node runs which contiguous run of layers.
   It minimises the predicted time of 1 token: the compute of each used node plus the crossing of each boundary.
5. A boundary costs the measured round trip between the 2 nodes.  
   Capacity is a hard limit: a plan never overflows a node.
6. A node that would only slow the pipeline gets no layers.  
   With up to a small number of nodes, the planner tries every order.
   Beyond that, it orders nodes by speed.
7. When 1 node is fastest, the head logs `single node is fastest; not splitting` and serves alone.

| Model | Cost of a node's run of layers |
|---|---|
| Wide-residual mixture of experts (DeepSeek V4.1) | Layers at `layer_ms`, plus the routed experts the cards do not hold at `miss_ms` each. Residency is the room left after the token mixers. The working set of a layer is the length of the routing prior of the file. A file without a prior is not split. |
| Dense transformer | Each layer at `layer_ms` on a card, or `miss_ms` on the host. The stack starts on the node that holds the request. |

When a split pays, the head calls `/api/pipeline/tail` on every later segment, the last first, then connects its own model to the first tail.

The tail reloads its layers through its own placement ladder and needs the model file locally.  
A failure logs `pipeline not formed (...); one node`, and the head serves alone.

Each segment keeps the recurrent states, the wide residual streams and the routed experts of its own layers.
A cut never falls at or before the layer that holds n-gram features, which hash the token ids only the first segment has.
A layer that reads the KV cache of an earlier layer stays in the segment of that layer.
A request's adapters reach every segment, and each applies them to its own layers.
The first segment builds the per-layer inputs of every layer, and each segment takes those of its own layers.
The first segment runs the image tower, and the spliced rows cross each cut with their rotary positions.
A cut model gives up its block draft and decodes without it.

## The wire between nodes

Control traffic is HTTP and JSON.  
Activations travel on a persistent TCP connection in binary frames.
A tail opens its wire port on every interface at a port the system assigns, and returns it from `/api/pipeline/tail`.
With a cluster secret, the connection is an encrypted link, see [Encryption](#encryption).

A frame is little endian:

| Field | Size | Content |
|---|---|---|
| magic | 4 bytes | The number `0x4C4D5731`. Another value is refused. |
| version | 2 bytes | A peer on another version is refused. |
| request id | 8 bytes | Matches a reply to its request. |
| sequence | 4 bytes | The sequence the frame belongs to. The head assigns it. |
| layer id | 4 bytes | The layer boundary, or the position of the first token for a pipeline boundary. |
| dtype | 1 byte | `F32`, `F16`, `BF16` or `Q8`. |
| rank | 1 byte | The number of dimensions. |
| shape | 4 bytes each | One value per dimension. |
| payload length | 8 bytes | Must equal the shape times the dtype size. |
| payload | the length | The raw bytes, written without a copy. |

A frame whose shape and length disagree, or whose length passes the cap, is refused before any allocation.

A pipeline link carries several frames in flight.
A segment hands a frame on and reads the next one without waiting for the answer.
The answers come back from the last segment through every segment, in the order of the frames.
The head reads them oldest first and checks each request id.
A chunk of a streamed prompt is a frame sent with no reply awaited, see [Streamed prefill](#streamed-prefill).
The multiplexed link, which would route replies by request id, is written and reached by no code path, see [Status](STATUS.md#sharding-for-dense-transformers).

Pipeline frames:

| Frame | Layer id | Shape and answer |
|---|---|---|
| Boundary | Position of the first token | `[1, tokens, hidden]` in the stream's dtype. The answer is `[1, vocab]` f32 logits. |
| Verify boundary | Top bit set | The answer holds the logits of every token, `[1, tokens, vocab]`. |
| Streamed chunk | Bit 30 set | A boundary of a prompt chunk that is not the last. No answer. |
| PLE boundary | As a boundary | One `Q8` byte for the operation, the tokens and the hidden width, the hidden state, then the per-layer inputs of the later layers, f32. The answer is a boundary's. |
| Positioned boundary | As a boundary | One `Q8` byte for the operation, the tokens and the hidden width, the hidden state, then the 3 rotary positions of each row, i32. The answer is a boundary's. |
| Narrowed boundary | As a boundary | One `Q8` byte for the operation, 1 byte for the form, 1 byte for the dtype the stage computed, 1 byte set when the narrowing must be exact, the tokens and the hidden width as u32, then the rows in the form. The answer is a boundary's. |
| Probe | 0 | One `Q8` byte for the operation, the count of segments crossed as u32, then bytes that only time the link. Each segment adds 1 to the count. The answer is a `Q8` frame of the count, its layer id `0xFFFFFFFF`. |
| Cut | Length to cut the KV caches back to | One `Q8` byte for the operation. The answer is an empty `Q8` frame. |
| End | none | One `Q8` byte. Every segment drops the KV of the sequence. The answer is an empty `Q8` frame. |
| Failure | 1 when the sequence waits for room, else 0 | A non-empty `Q8` answer holding the message. |

A segment that fails a frame hands on, in its place, a `Q8` frame that carries the failure.
The last segment answers it with the failure, so the answers keep the order of the frames.

A prefill chunk and a decode step are the same frame.  
Each segment keeps the KV cache of its own layers, one per sequence.

## Boundary forms

The head sends each boundary in the narrowest form its link needs, within what `fidelity` allows.

| Form | Bytes of a row of `hidden` values | Values read back |
|---|---|---|
| As computed | `hidden` times the size of the stage's dtype | Every value |
| 16 bits | `2 * hidden` | F16 when every finite value stays finite in it, else BF16 |
| 8 bits | `hidden + 4` | A signed byte a value and an f32 scale a row. The scale is the row's largest magnitude over 127. Each value is within half the scale. |

The 8-bit form is the per-token absmax quantisation of activations that LLM.int8() and SmoothQuant use.
The segment that reads a narrowed boundary widens it back to the dtype the stage computed.

| `fidelity` | Forms allowed | Budget of a lossy form |
|---|---|---|
| `reference` | As computed, and 16 bits when every value reads back with the same bits | No lossy form |
| `balanced` | As computed, and 16 bits within the budget | The model's noise |
| `fast` | As computed, and 16 bits and 8 bits each within the budget | The multiple of the noise that `fast` accepts for streamed experts, see [Streamed mixtures](CONFIGURATION.md#streamed-mixtures-deepseek-v41) |

The head times the link once the pipeline forms:

1. It sends probes of 2 sizes: the smallest probe, and one as large as a prompt chunk's boundary in f32.
2. Every segment hands a probe on and adds 1 to its count. The last segment answers with the count of cuts.
3. The probes go in rounds of both sizes. A round that times neither size faster than before ends the probe.
4. The difference of the 2 fastest times over the difference of their bytes is the time of a byte through every cut.
   Each cut takes an equal share of it.
5. The head logs the cuts, the bandwidth of a cut and the latency.

The pipeline then serves at once, its boundaries in the forms that change no value.
The head calibrates each lossy form the level allows on the bundled text the quality harness reads, 1 run at a time between requests:

1. It prefills the text through the cut with every boundary as computed: the exact run.
2. It runs the noise through the cut, every boundary as computed.
   The first token goes as a decode step, and the others in batches of a draft verify.
   A verified row computes as the decode step it stands for, so the run gives the tokens decoded 1 at a time.
   The noise is the mean KL of this run against the exact run, as the quality harness measures it.
3. It prefills the text through the cut with every boundary in each lossy form.
4. A form is kept when its mean KL against the exact run fits the budget of the level, over the text and over each half of it.
5. The head logs the noise, the budget, the divergence of each form and whether it is kept.
   The boundaries then cross in the forms kept.

A run takes the model only while no request runs.
A request that arrives during a run waits for 1 forward of it at most.
The run then gives way and keeps nothing, and it runs again once no request runs.
Every run starts from an empty cache on every node, and leaves the caches empty.
The text is cut to the context of the head.
Without a text the model reads, no lossy form is kept.

The forms a calibration kept stay in the process.
Their key is the model file, the nodes and layer ranges of the cut, and `fidelity`.
A pipeline formed again under the same key takes them without a calibration.

The head times its own layers for each boundary.
The form is the widest one kept whose bytes cross 1 cut within that time.
When none does, the form is the narrowest one kept.

A form that cannot hold the rows gives way to the next wider one:

- 8 bits do not hold a row with a value that is not finite.
- At `reference`, 16 bits do not hold a value they round.

Every later segment hands its own rows on in the form it received, with the same fallback.
The last segment answers with f32 logits, as for any boundary.
A PLE, positioned or wide boundary crosses as computed.

A segment of a build without narrowed forms answers the probe with a failure.
The head then sends every boundary as computed.
The frame version stays 3.

## Streamed prefill

A prompt longer than one prefill chunk streams its chunks down the pipeline.
The chunk size is the prefill chunk of the head, the one a single node uses.

1. The head runs chunk 1 through its layers and sends its boundary as a streamed chunk.
2. The head runs chunk 2 while the next segment runs chunk 1.
3. Each segment runs a chunk, sends it on as a streamed chunk and reads the next one.
4. The last chunk travels as a plain boundary. The last segment answers it with the logits.

Every node works on a chunk of its own at once.
With `n` chunks and `s` segments of equal speed, the logits come after `n + s - 1` chunk times instead of `n * s`.

Each segment writes the KV of the chunks in the order they arrive, the same order as a sequential prefill.
The logits and the KV equal those of a prefill that waits for each chunk, bit for bit on the CPU build.
A chunk starts where the chunk before it ended, and a segment refuses one that does not.

A failure inside a streamed prompt:

- A segment that fails a chunk drops the chunks after it and answers the last chunk with the reason.
- The head then cuts every segment back to where the prompt started, and the request fails with that reason.
- The pipeline keeps serving, and the prompt can be read again.
- A link that drops leaves the head unusable, as for any other frame.

## Several sequences

A pipeline runs several sequences at once.
Each node keeps a KV cache per sequence for its own layers.

- The layers of a node hold the caches of one sequence.
- The caches of the other sequences wait beside them.
- A frame of another sequence exchanges the caches. No row is copied.
- A sequence a node has not seen starts there with empty caches at its first frame.

The head runs 1 step of each of several sequences in one pass:

1. It runs the step of sequence 1 through its layers and hands the boundary on.
2. It does the same for sequence 2, then the next ones, without reading an answer.
3. It then reads the answers, oldest first.

While a segment runs the step of one sequence, the segment before it runs the next one's.
With `k` sequences and `s` segments of equal speed, a round of steps takes `k + s - 1` step times instead of `k * s`.
Each sequence gets the logits it gets when served alone, bit for bit on the CPU build.

A verify and its cut name their sequence, and touch the KV of that sequence alone.
A sequence that ends sends an end frame, and every node drops its KV.
A step that fails cuts its sequence back to where the step started, on every node.

A new sequence waits when a node cannot hold it:

- The model of the node keeps state outside its KV caches: a token mixer state, a cache cut over cards, a host tier, an indexer cache, a quantised cache on a card or a wide residual.
- The node has less free memory than the caches of the sequence it already runs take.

The node answers that the sequence waits, and the sequence then holds nothing on any node.
The engine sends the requests of a pipeline head through it 1 at a time, as the sequence 0.

Every node of a pipeline speaks frame version 3. A node of an older build speaks version 1 or 2 and is refused by name.
