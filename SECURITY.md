# Security

## Default

The default configuration assumes localhost.  
It has no authentication and no rate limit, and the API can delete models from disk.
That suits 1 person on 1 machine.

Before the daemon listens on any other address, set `require_auth`, `api_keys` and `rate_limit_per_minute` under `[server]` in `config.toml`.  
The daemon refuses to start on an address other than loopback without `require_auth` or a `[cluster]` secret.
With the secret and without `require_auth`, other machines reach only the cluster routes, signed by the secret.
The client routes then answer connections from this machine alone.
Serving clients over the network needs `require_auth` and `api_keys`.
The listening address is the security boundary.
Inside it, a web page in the user's browser is kept out without a key:

- The API refuses a request from a page whose origin is not loopback.
- The API refuses a request addressed to a host name that is not this server's, which stops DNS rebinding.

A cluster that crosses a network sets `secret` under `[cluster]`.
Its nodes then refuse any node without the secret, see [Authentication](docs/CLUSTER.md#authentication).
A node without the secret shows its peers but sends them no request and copies no model from them.

Prompts leave the machine only for a peer you configured, in `[cluster]` or as `prefill_peer`.  
The network is reached to fetch a model you asked for, and by cluster nodes announcing themselves when configured.  
It is reached to fetch an image given by URL only from a host listed in `image_fetch_hosts` under `[inference]`.
The list is empty by default and fetches nothing.  
Logs carry lengths and counts, never a prompt or a generated text.

## Reporting

Open a private security advisory on the repository.
If that is unavailable, open an issue that says only that you found something and asks where to send it.  
Publish no working exploit.

Include:

- What you did, what happened, what you expected.
- A proof of concept, which beats a description.
- A commit hash, which beats "latest".

There is no bounty and no response-time commitment.
Reports are read and answered when seen.

## Scope

| In scope | Out of scope |
|---|---|
| Anything that reaches past what the API should expose | The unauthenticated default |
| Reading or writing outside the configured model and cache directories | Resource exhaustion with no rate limit configured |
| Executing code from a model file or a prompt | Model output: what a model generates is the model's, and no filtering is claimed |
| Network requests the server was not asked to make | |
