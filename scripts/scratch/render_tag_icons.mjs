import fs from 'node:fs/promises';
import path from 'node:path';
import { execFileSync } from 'node:child_process';

// Local-only display sizes; does not generate or alter source art. -- PI/Sol
const dir = path.resolve(import.meta.dirname, '../../.local/tag-icon-proof');
const slugs = process.argv.slice(2);
if (!slugs.length) throw new Error('Pass icon slugs, e.g. rules stoic');
for (const slug of slugs) {
  for (const size of [16,20,24,32,48,128,256]) execFileSync('convert',[path.join(dir,`${slug}.png`),'-resize',`${size}x${size}`,path.join(dir,`${slug}-${size}.png`)]);
  execFileSync('convert',['-size','650x280','xc:white','-font','DejaVu-Sans','-fill','black','-pointsize','16','-gravity','NorthWest','-annotate','+20+12',slug[0].toUpperCase()+slug.slice(1),...[16,20,24,32,48].flatMap((size,i)=>[path.join(dir,`${slug}-${size}.png`),'-geometry',`+${20+i*88}+70`,'-composite','-pointsize','12','-annotate',`+${20+i*88}+140`,`${size}px`]),path.join(dir,`${slug}-128.png`),'-geometry','+500+50','-composite','-annotate','+535+195','128px',path.join(dir,`${slug}-proof.png`)]);
}
execFileSync('convert',[...slugs.map(s=>path.join(dir,`${s}-proof.png`)),'-append',path.join(dir,'tag-size-proof.png')]);
const costs = await Promise.all(slugs.map(async s=>JSON.parse(await fs.readFile(path.join(dir,`${s}.receipt.json`),'utf8')).usage.cost));
await fs.writeFile(path.join(dir,'index.html'),`<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Tag icon proofs</title><style>body{font:18px/1.5 Georgia,serif;background:#faf9f6;color:#111;max-width:740px;margin:40px auto;padding:0 20px}p.samples{display:flex;gap:24px;flex-wrap:wrap;align-items:center}span.sample{display:inline-flex;gap:6px;align-items:center}img{mix-blend-mode:multiply}small{font:12px system-ui}a{color:inherit}footer{font:13px system-ui;margin-top:40px}</style><h1>Tag icon proofs</h1><p>One generated PNG per tag. Drafts for your review.</p>${slugs.map((s,i)=>`<section><h2>${s[0].toUpperCase()+s.slice(1)}</h2><a href="${s}.png"><img width="256" height="256" src="${s}-256.png" alt="${s} line-art proof"></a><p class="samples">${[16,20,24,32,48].map(size=>`<span class="sample"><img width="${size}" height="${size}" src="${s}-${size}.png" alt="">${s} <small>${size}px</small></span>`).join('')}</p><small>Actual generation cost: $${costs[i].toFixed(5)} USD.</small></section>`).join('')}<footer>PI/Sol. Generated PNGs; no integration or publication approval implied.</footer></html>`);
console.log(`Rendered ${slugs.join(', ')} at ${dir}`);
