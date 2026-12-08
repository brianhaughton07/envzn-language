// VS Code client for the Envzn language server (DESIGN_QUEUE #30 Phase 2).
//
// The extension shipped grammar-only until now; this adds the LSP client. It is
// the one client in the set that needs a package install (`vscode-languageclient`
// is the only supported way to speak LSP from a VS Code extension) — vim and
// emacs need nothing beyond their own LSP plugin.
//
//     cd editors/vscode && npm install
//
// Settings: `envzn.repo` (checkout providing the server) and `envzn.python`.

const path = require('path');
const fs = require('fs');
const vscode = require('vscode');
const { LanguageClient, TransportKind } = require('vscode-languageclient/node');

let client;

// Where is the Envzn checkout? Tried in order; the first that actually holds a
// server wins. `__dirname/../..` is right only when the extension is running
// FROM the checkout (a symlink, or --extensionDevelopmentPath) — once installed
// from a .vsix it resolves to ~/.vscode/extensions, which is why an install
// that "worked" showed no language server at all.
function candidateRoots(config) {
  const roots = [];
  const configured = config.get('repo');
  if (configured) roots.push(configured);
  roots.push(path.resolve(__dirname, '..', '..'));      // dev / symlink install
  for (const folder of vscode.workspace.workspaceFolders || []) {
    // the open folder, and each ancestor: a module like Json/ sits inside it
    let dir = folder.uri.fsPath;
    for (let i = 0; i < 6 && dir !== path.dirname(dir); i++) {
      roots.push(dir);
      dir = path.dirname(dir);
    }
  }
  roots.push(path.join(require('os').homedir(), 'Developer', 'Envzn'));
  return roots;
}

function findServer(config) {
  for (const root of candidateRoots(config)) {
    const server = path.join(root, 'editors', 'lsp', 'server.py');
    if (fs.existsSync(server)) return server;
  }
  return null;
}

// The compiler needs Python >= 3.10 (it uses `X | None` at runtime). A
// GUI-launched VS Code has a minimal PATH, where `python3` is macOS's system
// 3.9.6 — so trusting PATH means the server starts, refuses every buffer, and
// the developer sees a configuration error instead of their code. Probe.
function resolvePython(config) {
  const { execFileSync } = require('child_process');
  const configured = config.get('python');
  const candidates = configured ? [configured] : [
    'python3.13', 'python3.12', 'python3.11', 'python3.10', 'python3',
    '/opt/homebrew/bin/python3', '/usr/local/bin/python3',
    '/opt/anaconda3/bin/python3',
  ];
  for (const py of candidates) {
    try {
      const out = execFileSync(py, ['-c',
        'import sys; print(1 if sys.version_info[:2] >= (3, 10) else 0)'],
        { encoding: 'utf8', timeout: 4000, stdio: ['ignore', 'pipe', 'ignore'] });
      if (out.trim() === '1') return py;
    } catch (e) { /* not present, or too old — try the next */ }
  }
  // Nothing suitable: hand back whatever was asked for and let the server say
  // so in its own words, which name the version and the fix.
  return configured || 'python3';
}

function activate(context) {
  const config = vscode.workspace.getConfiguration('envzn');
  const server = findServer(config);

  if (!server) {
    // Say why, once. A silently absent language server is indistinguishable
    // from a language server that thinks your code is fine.
    vscode.window.showWarningMessage(
      'Envzn: could not find editors/lsp/server.py. Set "envzn.repo" to your ' +
      'Envzn checkout (looked in: ' + candidateRoots(config).join(', ') + ')');
    return;
  }

  const serverOptions = {
    command: resolvePython(config),
    args: [server],
    transport: TransportKind.stdio,
  };

  const clientOptions = {
    documentSelector: [{ scheme: 'file', language: 'envzn' }],
    // The server analyses the whole module, so it reports on files the editor
    // may not have open; nothing here needs to watch the filesystem.
    synchronize: {},
  };

  client = new LanguageClient('envzn-lsp', 'Envzn Language Server',
    serverOptions, clientOptions);

  // Say what was resolved, before anything can go wrong with it. Both of these
  // were guesswork during Phase 2-5 and cost real time: which interpreter got
  // picked (macOS system python3 is 3.9 and CANNOT run the compiler), and which
  // checkout the server came from (a .vsix install is not inside the repo).
  client.outputChannel.appendLine(`envzn: server   ${server}`);
  client.outputChannel.appendLine(`envzn: python   ${serverOptions.command}`);
  client.outputChannel.appendLine(`envzn: checkout ${path.resolve(server, '..', '..', '..')}`);

  // vscode-languageclient v8+ returns a Promise from start(), NOT a Disposable
  // — pushing its result into subscriptions throws when the extension unloads.
  // The client itself is disposable; deactivate() stops it.
  context.subscriptions.push(client);

  // A restart command. The server is a subprocess holding a cached symbol
  // document per module; after `make install` or a compiler promote, restarting
  // is the difference between stale answers and correct ones — and beats
  // reloading the whole window.
  context.subscriptions.push(
    vscode.commands.registerCommand('envzn.restartServer', async () => {
      try {
        await client.restart();
        vscode.window.setStatusBarMessage('Envzn: language server restarted', 3000);
      } catch (err) {
        vscode.window.showErrorMessage(
          `Envzn: restart failed — ${err && err.message ? err.message : err}`);
      }
    }));

  // And a way to read the log without hunting for the channel in a dropdown.
  context.subscriptions.push(
    vscode.commands.registerCommand('envzn.showLog', () => {
      client.outputChannel.show(true);
    }));

  client.start().catch((err) => {
    vscode.window.showErrorMessage(
      `Envzn: language server failed to start — ${err && err.message ? err.message : err}. ` +
      `Run "Envzn: Show Language Server Log" for detail.`);
  });
}

function deactivate() {
  return client ? client.stop() : undefined;
}

module.exports = { activate, deactivate };
