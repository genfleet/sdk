import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const distRoot = path.resolve(__dirname, '..', 'dist');
const sdkRoot = path.join(distRoot, 'sdk');

if (!fs.existsSync(sdkRoot)) {
  console.error(`Build output missing: ${sdkRoot}`);
  process.exit(1);
}

const htmlFiles = [];
function walk(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) walk(full);
    else if (entry.name.endsWith('.html')) htmlFiles.push(full);
  }
}
walk(sdkRoot);

const idsByFile = new Map();
for (const file of htmlFiles) {
  const html = fs.readFileSync(file, 'utf8');
  const ids = new Set();
  for (const m of html.matchAll(/\bid="([^"]+)"/g)) {
    ids.add(m[1]);
  }
  idsByFile.set(file, ids);
}

const broken = [];
for (const file of htmlFiles) {
  const html = fs.readFileSync(file, 'utf8');
  const relSource = path.relative(distRoot, file);

  for (const m of html.matchAll(/\bhref="([^"]+)"/g)) {
    const href = m[1];
    if (
      href.startsWith('http://') ||
      href.startsWith('https://') ||
      href.startsWith('mailto:') ||
      href.startsWith('javascript:')
    ) {
      continue;
    }

    const [rawPath, fragment] = href.split('#');
    let targetFile;

    if (!rawPath) {
      targetFile = file;
    } else if (rawPath.startsWith('/sdk/')) {
      const sub = rawPath.slice('/sdk/'.length);
      const candidate = path.join(sdkRoot, sub);
      if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
        targetFile = candidate;
      } else if (fs.existsSync(path.join(candidate, 'index.html'))) {
        targetFile = path.join(candidate, 'index.html');
      } else if (fs.existsSync(candidate + '.html')) {
        targetFile = candidate + '.html';
      } else {
        broken.push(`${relSource}: broken link ${href}`);
        continue;
      }
    } else if (rawPath.startsWith('/')) {
      // Absolute link outside /sdk/
      broken.push(`${relSource}: internal link missing /sdk/ base: ${href}`);
      continue;
    } else {
      const candidate = path.resolve(path.dirname(file), rawPath);
      if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
        targetFile = candidate;
      } else if (fs.existsSync(path.join(candidate, 'index.html'))) {
        targetFile = path.join(candidate, 'index.html');
      } else {
        broken.push(`${relSource}: broken relative link ${href}`);
        continue;
      }
    }

    if (fragment && targetFile.endsWith('.html')) {
      const ids = idsByFile.get(targetFile);
      if (ids && !ids.has(fragment)) {
        broken.push(`${relSource}: missing anchor #${fragment} in ${path.relative(distRoot, targetFile)} (from ${href})`);
      }
    }
  }
}

if (broken.length > 0) {
  console.error(`Found ${broken.length} broken internal link(s):\n` + broken.join('\n'));
  process.exit(1);
}

console.log(`Checked ${htmlFiles.length} HTML pages: 0 broken internal links.`);
