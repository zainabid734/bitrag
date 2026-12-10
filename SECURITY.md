# Security

bitrag runs a local language model as a coding agent. Treat model output as
untrusted.

## Safety defaults

- Every file edit and shell command requires explicit confirmation.
- Tool paths are confined to the workspace plus explicit `--allow-read` roots.
- Credential-like files and repository internals are blocked unless
  `--allow-sensitive` is set.
- Commands run without a shell; pipes, redirection, globs, and shell wrappers
  such as `cmd`, PowerShell, and `sh` are rejected.
- File, shell, and model text is stripped of terminal escapes and control
  characters before display.
- Tool results and inline attachments are defanged so they cannot forge
  `<tool_call>` protocol frames.

## Reporting

Please report vulnerabilities privately to the maintainers rather than opening a
public issue. Include the bitrag version, Python version, operating system, and a
minimal reproduction.
