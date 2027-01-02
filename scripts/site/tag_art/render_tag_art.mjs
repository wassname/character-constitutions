import fs from 'node:fs/promises';
import path from 'node:path';
import { execFileSync } from 'node:child_process';

// Contact sheets for visual review at 128px and the 48px website tag size. -- PI/Sol
const root = path.resolve(import.meta.dirname, '../../..');
const assets = path.join(root, 'assets/tag-art');
const out = path.join(root, '.local/tag-art-generation');
const catalog = JSON.parse(await fs.readFile(path.join(assets, 'catalog.json'), 'utf8')).icons;
const slugs = Object.keys(catalog);
for (const size of [128, 48]) {
  const tiles = [];
  for (const [index, slug] of slugs.entries()) {
    const thumb = path.join(out, `${slug}-${size}.png`);
    execFileSync('convert', [path.join(assets, `${slug}.webp`), '-resize', `${size}x${size}`, thumb]);
    const tile = path.join(out, `${slug}-tile-${size}.png`);
    execFileSync('convert', ['-size', '184x180', 'xc:white', thumb, '-geometry', `+${(184-size)/2}+12`, '-composite', '-font', 'DejaVu-Sans', '-pointsize', '12', '-fill', 'black', '-gravity', 'North', '-annotate', '+0+150', `${index+1}. ${catalog[slug].labels[0]}`, tile]);
    tiles.push(tile);
  }
  execFileSync('montage', [...tiles, '-tile', '5x', '-geometry', '184x180+0+0', '-background', 'white', path.join(out, `contact-sheet-${size}.png`)]);
}
const receipts = JSON.parse(await fs.readFile(path.join(assets, 'receipts.json'), 'utf8'));
console.log(JSON.stringify({icons: slugs.length, reused: 1, newCost: Object.entries(receipts).filter(([slug])=>slug!=='stoic').reduce((sum,[,r])=>sum+r.usage.cost,0), output: out}));
