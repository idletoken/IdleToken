# Security

## Reporting

Email **security@idletoken.ai** or open a GitHub security advisory. Keep exploitable issues private. Include the version, operating system, a minimal reproduction and the observed result. Remove prompts, tokens, credentials and personal paths. We aim to acknowledge reports within a few days.

## Local service

- The local source application serves the selected model on `127.0.0.1`. Requests with an Origin header are refused. Other software running on the same machine can reach a loopback port. Set an API token when access must be restricted and keep the token out of prompts, clipboard examples and diagnostic reports.
- The desktop accepts service status only for its own supervised instance. A launch checks the chosen device, model, parameters, program and component files. Until the service is ready, connection instructions stay unavailable.
- Treat model answers as untrusted text. Review links and proposed software changes. Inline images require explicit support from the active instance. Keep sensitive files, conversations and application data private.
- Local inference works without login. The official desktop adds proprietary online features that require separate permissions. The public build contains the local application and its local API. It has no remote inference transport.

## Model and software inputs

The built-in catalog pins file sizes and SHA-256 digests. Partial transfers are retained for resumption and files are checked before activation. The optional independent distribution channel uses build-time trust roots, signed metadata, compatibility checks and revocations. A model approval alone cannot authorize executable code. A failed integrity check should be investigated before retrying.

Local generation with already verified assets needs no inference server outside the computer. Fetching missing weights, dependencies or catalog updates can require network access. The build process itself can also fetch pinned upstream archives. See [source builds](docs/local-source-build.md).

## Verifying an installer

Obtain official personal installers from [IdleToken releases](https://github.com/idletoken/IdleToken/releases). Compare the SHA-256 of the downloaded file with the digest for that asset. Respect operating-system signing and security checks. Stop if the origin, digest or signature is unexpected. Support will never ask you to share a token or private key, run an unofficial repair tool or install an accelerator from a message attachment.

The independent source build makes a development executable. It does not produce an official installer or an application updater. A public commit identifies only the open components of an official package.

For archived installers that shipped a signed provenance record, [verify the record](scripts/verify_release.sh) and [check the historical log](scripts/release_transparency.sh) using the [archive instructions](releases/README.txt). Obtain the [published key](scripts/release-channels.json) from an independently trusted copy. These checks are separate from trust in model and runtime updates.
