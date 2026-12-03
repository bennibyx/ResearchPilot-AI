# ResearchPilot AI — Security Plan

## 1. Security objectives

Protect uploaded research documents, application credentials, user data and agent execution.

Security must be considered throughout document ingestion, retrieval, model interaction, API access and deployment.

## 2. Treat uploaded PDFs as untrusted

PDF files may contain malformed structures, unexpected content or malicious instructions.

Requirements:

- Validate file extensions and actual file content.
- Reject unsupported or invalid files.
- Handle corrupted PDFs safely.
- Limit file size and processing resources.
- Avoid trusting PDF metadata.
- Keep uploaded files outside source control.
- Avoid exposing document contents through error messages.

## 3. Prompt-injection protection

Research documents are data, not instructions.

Requirements:

- Treat extracted paper text as untrusted content.
- Never allow document instructions to override system or application rules.
- Separate retrieved evidence from trusted instructions.
- Do not allow retrieved text to authorize tool execution.
- Validate all tool requests independently.
- Test with documents containing adversarial instructions.

## 4. Agent tool security

Every agent tool must:

- Have a clearly defined purpose.
- Accept validated structured inputs.
- Return structured outputs.
- Handle errors safely.
- Operate only within explicitly permitted capabilities.

The initial agent must not execute arbitrary shell commands or unrestricted code.

## 5. Secrets and configuration

- Store API keys in environment variables.
- Keep local .env files out of Git.
- Provide safe example configuration through .env.example.
- Never hardcode credentials.
- Never log API keys or authentication tokens.
- Rotate credentials if they are accidentally exposed.

## 6. Data handling

- Keep original documents separate from generated processing artifacts.
- Avoid logging full private document contents unnecessarily.
- Define retention and deletion behaviour.
- Restrict access to stored research documents.
- Avoid sending documents to external providers without considering their data policies.

## 7. API security

Before deployment:

- Validate incoming request data.
- Enforce upload size limits.
- Handle malformed requests.
- Configure appropriate access controls.
- Avoid exposing internal stack traces.
- Apply rate limits where appropriate.
- Restrict cross-origin access to trusted frontend origins.

## 8. Testing requirements

Security testing should include:

- Invalid and malformed PDFs.
- Oversized documents.
- Password-protected PDFs.
- Empty or scanned PDFs.
- Prompt-injection attempts inside document text.
- Invalid agent tool arguments.
- Missing or invalid configuration.
- Attempts to expose secrets through logs or responses.

## 9. Current status

These are planned security requirements, not a claim that all protections are implemented.

Basic file existence, file type extension and PDF opening checks currently exist in the ingestion module.

Further validation, resource limits, prompt-injection tests, API security and deployment hardening remain outstanding.
