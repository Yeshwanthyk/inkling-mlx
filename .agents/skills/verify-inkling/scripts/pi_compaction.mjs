// Check which exact messages Pi keeps when compacting a document chat. No model inference.
import { execFileSync } from 'node:child_process';
import { readFileSync, realpathSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = fileURLToPath(new URL('../../../../', import.meta.url));
const pi = realpathSync(execFileSync('which', ['pi'], { encoding: 'utf8' }).trim());
const pkg = resolve(dirname(pi), '../..');
const { SessionManager, DEFAULT_COMPACTION_SETTINGS, estimateTokens } = await import(pathToFileURL(resolve(pkg, 'dist/index.js')));
const { prepareCompaction } = await import(pathToFileURL(resolve(pkg, 'dist/core/compaction/compaction.js')));
const { version } = JSON.parse(readFileSync(resolve(pkg, 'package.json'), 'utf8'));

// Use the same archive and chat tokenizer as the live Pi fixture. The length below
// includes the native Inkling template; Pi's own system wrapper adds a few tokens.
const fixtures = JSON.parse(execFileSync(resolve(root, '.venv/bin/python'), ['-c', [
  'from pathlib import Path',
  'import json,sys',
  'sys.path.insert(0,"llm.asm/00-engine/tests")',
  'from recall_fixture import load_tokenizer,make_case',
  't=load_tokenizer(Path("models/inkling-5.4"))',
  'template=t.apply_chat_template([{"role":"user","content":"MARKER"}], tokenize=False, add_generation_prompt=True, reasoning_effort="none")',
  'start,end=template.split("MARKER")',
  'def archive(n):',
  '    ids,_=make_case(t,n,31,"inkling")',
  '    text=t.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)',
  '    assert text.startswith(start) and text.endswith(end)',
  '    return text[len(start):len(text)-len(end) if end else None]',
  'print(json.dumps({n:archive(n) for n in (65536,131072)}))',
].join('\n')], { cwd: root, encoding: 'utf8', maxBuffer: 3_000_000 }));

const rows = [];
for (const [nativePromptTokens, archive] of Object.entries(fixtures)) {
  for (const laterTurns of [1, 6, 12]) {
    for (const keepRecentTokens of [8192, DEFAULT_COMPACTION_SETTINGS.keepRecentTokens]) {
      const session = SessionManager.inMemory();
      const user = text => session.appendMessage({ role: 'user', content: text, timestamp: 0 });
      // Isolate cut-point behavior from the summarizer. Keeping a recent message
      // whole can exceed keepRecentTokens when that message is a long document.
      user('Work through the archive and subsequent notes.');
      const archiveId = user(archive);
      for (let i = 0; i < laterTurns; i++) {
        user(`Note ${i}: ` + 'Reviewed entry. '.repeat(500));
        session.appendMessage({ role: 'assistant', content: [{ type: 'text', text: 'Recorded.' }],
          api: 'openai-completions', provider: 'inkling-local', model: 'inkling-mini', stopReason: 'stop',
          timestamp: 0, usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0 } });
      }
      const branch = session.getBranch();
      const prep = prepareCompaction(branch, { ...DEFAULT_COMPACTION_SETTINGS, reserveTokens: 4096, keepRecentTokens });
      if (!prep) throw Error('expected a legal Pi compaction boundary');
      session.appendCompaction('Controlled summary for projection measurement.', prep.firstKeptEntryId, prep.tokensBefore);
      const after = session.buildSessionContext().messages;
      const archiveRetained = after.some(msg => msg.role === 'user' &&
        (msg.content === archive || Array.isArray(msg.content) && msg.content.some(block => block.text === archive)));
      const wasKept = branch.findIndex(e => e.id === archiveId) >= branch.findIndex(e => e.id === prep.firstKeptEntryId);
      if (archiveRetained !== wasKept) throw Error('Pi projection disagrees with the selected cut point');
      rows.push({ nativePromptTokens: Number(nativePromptTokens), laterTurns, keepRecentTokens, archiveRetained,
        postCompactionEstimatedTokens: after.reduce((sum, msg) => sum + estimateTokens(msg), 0) });
    }
  }
}
console.log(JSON.stringify({ piVersion: version, mode: 'Pi session projection with a fixed summary, CPU only', rows }, null, 2));
