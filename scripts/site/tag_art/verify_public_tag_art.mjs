import fs from 'node:fs/promises';
import path from 'node:path';

// Verify deployed bytes, not just a successful CI status. -- PI/Sol
const root = path.resolve(import.meta.dirname, '../../..');
const base = new URL(process.argv[2]);
const revision = process.argv[3];
if (base.protocol !== 'https:' || !revision) throw new Error('Usage: node verify_public_tag_art.mjs https://host/ revision');
const catalog = JSON.parse(await fs.readFile(path.join(root, 'assets/tag-art/catalog.json'), 'utf8')).icons;
async function fetchDeployed(relative) {
  const url = new URL(relative, base);
  url.searchParams.set('verify', revision);
  const response = await fetch(url, { headers: { 'Cache-Control': 'no-cache' }, signal: AbortSignal.timeout(20000) });
  if (response.status !== 200 || new URL(response.url).origin !== base.origin) throw new Error(`${relative}: unexpected HTTP${response.status} or redirect ${response.url}`);
  return Buffer.from(await response.arrayBuffer());
}
for (const route of ['c/', 'c/tags/', 'c/stoic-musonius/', 'styles/tags/']) {
  const html = (await fetchDeployed(route)).toString('utf8');
  const images = [...html.matchAll(/class="tag-art"/g)].length;
  if (route === 'c/tags/' ? images !== Object.keys(catalog).length : images < 6) throw new Error(`${route}: unexpected tag art count ${images}`);
  const tooltips = [...html.matchAll(/data-tag-tip/g)].length;
  const labeledArt = route === 'styles/tags/' ? [...html.match(/<section class="tag-layout-labeled">([\s\S]*?)<\/section>/)[1].matchAll(/class="tag-art"/g)].length : 0;
  const expected = route === 'c/tags/' ? 0 : route === 'c/stoic-musonius/' ? images - 1 : images - labeledArt;
  if (tooltips !== expected) throw new Error(`${route}: expected ${expected} icon-only tags, got ${tooltips}`);
  if (!/style\.css\?v=[0-9a-f]{12}/.test(html) || !/site\.js\?v=[0-9a-f]{12}/.test(html)) throw new Error(`${route}: unversioned browser assets`);
  if (!html.includes('Coherent extrapolated volition (CEV)') || !html.includes('Assistance games')) throw new Error(`${route}: full tag names missing`);
  if (route === 'c/tags/' && !html.includes('assistance games cooperative inverse reinforcement learning cirl')) throw new Error('Historical assistance-game search aliases missing');
  console.log(`PASS ${new URL(route, base)}: HTTP200, ${images} tag images`);
}
const css = await fetchDeployed('style.css');
if (!css.equals(await fs.readFile(path.join(root, 'scripts/site/style.css')))) throw new Error('Public CSS differs from the approved local build');
console.log('PASS public stylesheet matches local source');
await Promise.all(Object.keys(catalog).map(async slug => {
  const bytes = await fetchDeployed(`tag-art/${slug}.webp`);
  if (!bytes.equals(await fs.readFile(path.join(root, `assets/tag-art/${slug}.webp`)))) throw new Error(`Public image differs: ${slug}`);
}));
console.log(`PASS all${Object.keys(catalog).length} public artwork files match local source, including office and revised reasoning family`);
console.log(`PUBLIC VERIFICATION COMPLETE: ${base}; revision ${revision}`);
