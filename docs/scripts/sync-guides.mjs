import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const docsRoot = path.resolve(__dirname, '..');
const repoRoot = path.resolve(docsRoot, '..');

// 1. Sync version from ../pyproject.toml into src/sdk-version.mjs
const pyproject = fs.readFileSync(path.join(repoRoot, 'pyproject.toml'), 'utf8');
const match = pyproject.match(/^version\s*=\s*"([^"]+)"/m);
if (!match) {
  throw new Error('Could not find version in pyproject.toml');
}
const sdkVersion = match[1];
fs.mkdirSync(path.join(docsRoot, 'src'), { recursive: true });
fs.writeFileSync(
  path.join(docsRoot, 'src', 'sdk-version.mjs'),
  `// Generated from pyproject.toml by scripts/sync-guides.mjs\nexport const SDK_VERSION = ${JSON.stringify(sdkVersion)};\n`
);

// 2. Sync docs/images -> docs/public/images
const imagesSrc = path.join(docsRoot, 'images');
const imagesDst = path.join(docsRoot, 'public', 'images');
fs.rmSync(imagesDst, { recursive: true, force: true });
fs.cpSync(imagesSrc, imagesDst, { recursive: true });

// 3. Sync docs/pages/** -> docs/src/content/docs/** (the site's own pages; docs.genfleet.ai syncs them too)
const pagesSrc = path.join(docsRoot, 'pages');
const contentDst = path.join(docsRoot, 'src', 'content', 'docs');
fs.rmSync(contentDst, { recursive: true, force: true });
fs.cpSync(pagesSrc, contentDst, { recursive: true });

// 4. Sync docs/guides/*.md -> docs/src/content/docs/guides/*.md
const guidesSrc = path.join(docsRoot, 'guides');
const guidesDst = path.join(docsRoot, 'src', 'content', 'docs', 'guides');
fs.rmSync(guidesDst, { recursive: true, force: true });
fs.mkdirSync(guidesDst, { recursive: true });

const README_ANCHOR_MAP = new Map([
  ['workflow-state-checkpoints-pauseresume-effect-claims', '/sdk/guides/state/'],
  ['publish-on-genfleet-private-beta', '/sdk/publish/'],
  ['operators-and-customers', '/sdk/guides/approvals-and-messaging/'],
  ['testing-your-agent', '/sdk/guides/agent-factory/#testing-it'],
  ['model-clients--genfleetmodel_clients', '/sdk/reference/api/#modelconfig'],
]);

function rewriteLinks(markdown) {
  // Rewrite ../../README.md#anchor -> site path
  let out = markdown.replace(/\]\(\.\.\/\.\.\/README\.md(?:#([^)]+))?\)/g, (_m, anchor) => {
    const mapped = anchor ? README_ANCHOR_MAP.get(anchor) : '/sdk/';
    return `](${mapped || '/sdk/'})`;
  });

  // Rewrite sibling guide links: foo.md or foo.md#bar -> /sdk/guides/foo/#bar
  out = out.replace(/\]\(([a-z0-9-]+)\.md(#[^)]*)?\)/g, (_m, slug, hash = '') => {
    return `](/sdk/guides/${slug}/${hash})`;
  });

  return out;
}

const files = fs.readdirSync(guidesSrc).filter((f) => f.endsWith('.md')).sort();
for (const file of files) {
  const raw = fs.readFileSync(path.join(guidesSrc, file), 'utf8');
  const lines = raw.split(/\r?\n/);
  let title = file.replace(/\.md$/, '');
  let bodyStart = 0;

  if (lines[0]?.startsWith('# ')) {
    title = lines[0].slice(2).trim().replace(/^`([^`]+)`/, '$1');
    bodyStart = 1;
    while (bodyStart < lines.length && lines[bodyStart].trim() === '') {
      bodyStart++;
    }
  }

  const body = rewriteLinks(lines.slice(bodyStart).join('\n'));
  const frontmatter = [
    '---',
    `title: ${JSON.stringify(title)}`,
    '---',
    '',
  ].join('\n');

  fs.writeFileSync(path.join(guidesDst, file), frontmatter + body);
}

console.log(`Synced ${files.length} guides and SDK version ${sdkVersion}.`);
