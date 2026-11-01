import fs from 'node:fs/promises';
import path from 'node:path';

// Reference-guided image proof; never prints credentials. -- PI/Sol
const root = path.resolve(import.meta.dirname, '../..');
const out = path.join(root, '.local/character-proof');
await fs.mkdir(out, { recursive: true });
const key = JSON.parse(await fs.readFile('/home/code/.pi/agent/auth.json', 'utf8')).openrouter.key;
const referenceUrl = 'https://raw.githubusercontent.com/wassname/w2schar-mini/main/writeup/assets/w2schar_labeled.png';
const referenceResponse = await fetch(referenceUrl);
if (!referenceResponse.ok) throw new Error(`Reference HTTP ${referenceResponse.status}`);
const referenceBytes = Buffer.from(await referenceResponse.arrayBuffer());
await fs.writeFile(path.join(out, 'reference.png'), referenceBytes);
const dataUrl = bytes => `data:image/png;base64,${bytes.toString('base64')}`;
const model = 'openai/gpt-image-2';
const style = `Create one finished square editorial illustration for a research website. Use the attached picture as a visual reference for its retro mechanical robot and restrained black pen drawing, but radically simplify its detail for a small thumbnail. STRICTLY BLACK INK ON PURE WHITE: no colour, no grey shading, no gradients, no paper texture. Clean expressive continuous contours, slightly hand-drawn but controlled, confident medium-weight outlines, rounded forms, very few interior lines. No crosshatching. One single adult-proportioned humanoid robot, never a second character. Recognisably the same robot: rounded slightly pear-shaped head, two short aerials, round ear discs, two black oval binocular eyes, simple rounded rectangular torso with a plain inset chest panel, round shoulder and knee joints, simple limbs and rounded feet. Body about three head-heights tall, not a baby or a mascot. Humble, quiet, gently curious manner, slight head tilt, relaxed shoulders; neither heroic nor preaching, no exaggerated cartoon grin. No clothing, human skin, beard or costume. Strong silhouette and one large uncomplicated identifying prop. Full robot fits inside the image, filling about 80 percent of height with clear white margins. Three-quarter front view. No text, letters, labels, numbers, border, logos, infographic arrows, background scenery or cast shadow. Must still read clearly when reduced to 96 by 96 pixels. No open chest, no compass, no books underfoot, no heart symbol.`;
const variants = [
  ['stoic', 'The robot stands quietly beside a single short plain Doric column, resting one hand lightly on its capital. The column reaches only the robot waist and has just two or three broad flutes. Other arm rests naturally. The column is the only prop. No ruins, no laurel wreath, no pedestal under robot.'],
  ['buddhist', 'Redraw the SAME robot from the first attached image, retaining its face, head shape, ear discs, torso and line weight. Remove the column completely. The robot is quietly seated cross-legged, hands gently cupping one plain round alms bowl in its lap. Calm, attentive posture, slightly lowered head. The bowl is the only prop. No lotus, halo, robes, temple or sacred marks. Keep robot sufficiently large in square composition.'],
  ['rules', 'Redraw the SAME robot from the first attached image, retaining its face, head shape, ear discs, torso and line weight. Remove the column completely. The robot stands with a modest attentive posture, holding one large simple clipboard at chest height, angled so the viewer sees its face. On the clipboard there are exactly three thick horizontal black strokes, and three small empty square boxes beside them; these are graphic marks, NOT words. Clipboard is the only prop. No pen or other objects. Both eyes and the robot silhouette stay visible.'],
];
let spent = 0;
for (const [slug, scene] of variants) {
  const refs = slug === 'stoic' ? [referenceBytes] : [await fs.readFile(path.join(out, 'stoic.png')), referenceBytes];
  const payload = { model, prompt: `${style}\n\nSCENE: ${scene}`, aspect_ratio: '1:1', quality: 'high', n: 1, output_format: 'png', background: 'opaque', input_references: refs.map(bytes => ({type:'image_url',image_url:{url:dataUrl(bytes)}})), provider: { only: ['openai'], allow_fallbacks: false } };
  await fs.writeFile(path.join(out, `${slug}.prompt.txt`), payload.prompt);
  await fs.writeFile(path.join(out, `${slug}.request.json`), JSON.stringify({...payload, input_references: slug === 'stoic' ? ['reference.png'] : ['stoic.png', 'reference.png']}, null, 2));
  console.log(`Generating ${slug} with ${model} via OpenRouter/OpenAI`);
  const response = await fetch('https://openrouter.ai/api/v1/images', { method: 'POST', headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' }, body: JSON.stringify(payload), signal: AbortSignal.timeout(480000) });
  const result = await response.json();
  if (!response.ok || result.error) { await fs.writeFile(path.join(out, `${slug}.error.json`), JSON.stringify(result, null, 2)); throw new Error(`${slug}: HTTP ${response.status}, ${JSON.stringify(result.error)}`); }
  if (result.data.length !== 1 || result.data[0].media_type !== 'image/png') throw new Error(`Unexpected ${slug} image response`);
  await fs.writeFile(path.join(out, `${slug}.png`), Buffer.from(result.data[0].b64_json, 'base64'));
  const receipt = {...result, data: result.data.map(({b64_json, ...rest}) => ({...rest, base64_length: b64_json.length})), reference_url: referenceUrl, generated_at: new Date().toISOString(), model};
  await fs.writeFile(path.join(out, `${slug}.receipt.json`), JSON.stringify(receipt, null, 2));
  spent += result.usage.cost;
  console.log(`Saved ${slug}.png; cost USD ${result.usage.cost}; cumulative USD ${spent.toFixed(4)}`);
  if (spent > 0.65 && slug !== 'rules') throw new Error('Proof budget guard: stop before another request');
}
console.log(`PROOF COMPLETE: ${out}; total USD ${spent.toFixed(4)}`);
