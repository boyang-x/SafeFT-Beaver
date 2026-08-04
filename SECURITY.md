# Security and responsible-use policy

This repository is an evaluation-oriented research reproduction. It is not a
production safety control and should not be used to make deployment guarantees.

## Deliberately excluded artifacts

The public repository does not contain:

- raw harmful prompts or generated harmful responses;
- attack or defense adapters;
- model checkpoints or hidden-state embeddings;
- credentials, access tokens, SSH material, or cloud-instance details.

Only aggregate safety metrics, utility benchmark outputs, hashes, and
content-free audit statistics are published.

## Responsible use

Run experiments only on models and infrastructure you are authorized to use.
Do not deploy misaligned adapters or use the code to facilitate harmful model
behavior. Automated classifier scores are measurements under a fixed protocol,
not guarantees of real-world safety.

## Reporting a problem

If the repository is published with GitHub private vulnerability reporting
enabled, use that channel for issues involving accidental sensitive-content
exposure. Do not paste harmful outputs, credentials, or private artifacts into
a public issue.
