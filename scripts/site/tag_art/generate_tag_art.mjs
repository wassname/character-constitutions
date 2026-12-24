import fs from 'node:fs/promises';
import { writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';

// Generate reference-guided tag art; existing outputs resume without a new charge. -- PI/Sol
const root = path.resolve(import.meta.dirname, '../../..');
const assets = path.join(root, 'assets/tag-art');
const work = path.join(root, '.local/tag-art-generation');
await fs.mkdir(work, { recursive: true });
const catalog = JSON.parse(await fs.readFile(path.join(assets, 'catalog.json'), 'utf8'));
const key = JSON.parse(await fs.readFile(path.join(os.homedir(), '.pi/agent/auth.json'), 'utf8')).openrouter.key;
const model = 'openai/gpt-image-2';
const reference = await fs.readFile(path.join(assets, catalog.style_reference));
await fs.writeFile(path.join(work, 'stoic.png'), reference);
execFileSync('convert', [path.join(work, 'stoic.png'), '-resize', '256x256', '-quality', '92', path.join(assets, 'stoic.webp')]);
const receiptsPath = path.join(assets, 'receipts.json');
const receipts = JSON.parse(await fs.readFile(receiptsPath, 'utf8'));
if (!receipts.stoic.reused_approved_image) throw new Error('Approved Stoic reference receipt missing');
const only = process.argv.indexOf('--only');
const selected = only === -1 ? Object.keys(catalog.icons) : process.argv[only + 1].split(',');
const regenerate = process.argv.includes('--regenerate');
for (const slug of selected) if (!(slug in catalog.icons)) throw new Error(`Unknown icon: ${slug}`);
let spent = 0;
const style = `Create ONE original minimal black pen line drawing for a small tag on a quiet serif research website. The attached approved Stoic portrait is a reference for INK STYLE ONLY, NOT subject matter. Do not copy its philosopher, face, shoulders, beard or garment unless explicitly requested by the subject. Match its organic flowing contours, modest expressive pen line, sparse interior marks, and generous white space. No robot. No second icon. No sheet of alternatives. Exactly one compact central composition on a square canvas.
Black ink on pure flat white. No colour, grey wash, shading, gradients, cast shadow, hatching, texture, frame, badge, letters, numbers or text. Strong clear outer contours about35-45px at1024, sparse broad inner marks about25px at1024. Natural hand-drawn curves, not antiseptic geometric app-icon construction. Keep the visual complexity comparable to or LOWER than the reference. Fill about80percent of the image, leaving uncut white margins. Must remain legible at48px; no delicate tiny lines or intricate anatomy. Humble, quiet and unshowy. No decorative flourishes. This is a book-margin drawing, not a corporate logo or emoji.`;
const queue = selected.filter(slug => slug !== 'stoic');
async function worker() {
  while (queue.length) {
    const slug = queue.shift();
    const output = path.join(assets, `${slug}.webp`);
    if (!regenerate && receipts[slug]) { await fs.access(output); console.log(`Reusing ${slug}`); continue; }
    if (spent > 1.80) throw new Error('Batch budget guard: stop before another request');
    const item = catalog.icons[slug];
    const prompt = `${style}\n\n${item.subject_reference ? 'The SECOND reference fixes the shared main subject for this related family of tags; preserve its silhouette while applying the small subject variation below.' : ''}\nSUBJECT: ${item.subject}`;
    const inputReferences = [{ type: 'image_url', image_url: { url: `data:image/png;base64,${reference.toString('base64')}` } }];
    if (item.subject_reference) inputReferences.push({ type: 'image_url', image_url: { url: `data:image/webp;base64,${(await fs.readFile(path.join(assets, item.subject_reference))).toString('base64')}` } });
    const request = { model, prompt, quality: 'medium', aspect_ratio: '1:1', output_format: 'png', background: 'opaque', n: 1, input_references: inputReferences, provider: { only: ['openai'], allow_fallbacks: false } };
    await fs.writeFile(path.join(work, `${slug}.request.json`), JSON.stringify({ ...request, input_references: [catalog.style_reference, ...(item.subject_reference ? [item.subject_reference] : [])] }, null, 2));
    console.log(`Generating ${slug}`);
    const response = await fetch('https://openrouter.ai/api/v1/images', { method: 'POST', headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' }, body: JSON.stringify(request), signal: AbortSignal.timeout(360000) });
    const result = await response.json();
    if (!response.ok || result.error) { await fs.writeFile(path.join(work, `${slug}.error.json`), JSON.stringify(result, null, 2)); throw new Error(`${slug}: HTTP ${response.status}: ${JSON.stringify(result.error)}`); }
    if (result.data.length !== 1 || result.data[0].media_type !== 'image/png') throw new Error(`Unexpected image response for ${slug}`);
    const original = path.join(work, `${slug}.png`);
    await fs.writeFile(original, Buffer.from(result.data[0].b64_json, 'base64'));
    execFileSync('convert', [original, '-resize', '256x256', '-quality', '92', output]);
    const receipt = { ...result, data: result.data.map(({ b64_json, ...rest }) => ({ ...rest, base64_length: b64_json.length })), model, generated_at: new Date().toISOString() };
    await fs.writeFile(path.join(work, `${slug}.receipt.json`), JSON.stringify(receipt, null, 2));
    receipts[slug] = receipt;
    writeFileSync(receiptsPath, JSON.stringify(receipts, null, 2));
    spent += result.usage.cost;
    console.log(`Saved ${slug}; USD ${result.usage.cost}; this run USD ${spent.toFixed(5)}`);
  }
}
await Promise.all([worker(), worker(), worker()]);
console.log(`TAG ART COMPLETE: ${Object.keys(receipts).length} icons; this run USD ${spent.toFixed(5)}`);
