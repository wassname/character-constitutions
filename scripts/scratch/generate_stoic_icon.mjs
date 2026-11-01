import fs from 'node:fs/promises';
import path from 'node:path';

// Generate one Stoic portrait icon for user review. -- PI/Sol
const out = path.resolve(import.meta.dirname, '../../.local/tag-icon-proof');
const key = JSON.parse(await fs.readFile('/home/code/.pi/agent/auth.json', 'utf8')).openrouter.key;
const prompt = `Create one minimal black pen line-art tag illustration for STOIC PHILOSOPHY. Subject: a single small head-and-shoulders bust of an ancient Stoic philosopher, in gentle three-quarter view, wearing a plain draped garment, with a short simple beard. Calm thoughtful expression, modest slightly lowered head, neither stern nor heroic. This is a generic philosopher, not a claimed portrait of Marcus Aurelius or Musonius Rufus. No laurel wreath, crown, halo, weapons, column, pedestal, scroll, robot or background objects.
Drawing style: sparse expressive black ink on plain white, like a humble book-margin pen drawing. Organic flowing contours with slight natural irregularity, not an antiseptic geometric app icon and not a generic corporate logo. Make the silhouette distinctive with a clear simple forehead/nose profile, beard outline, and two draped shoulder strokes. Use only a FEW broad interior marks: one brow/eye stroke, one nose curve, one mouth line, two broad beard marks. Hair is just one or two broad contours, never dozens of curls. No shading or crosshatching, no grey washes, no gradients, no texture. No realistic skin detail or fine mechanical detail. No words, numbers, frame or labels.
Must remain recognisable as a thoughtful classical philosopher at very small tag sizes. Bold clear outer contour (about 35-45px at1024), restrained broad inner strokes (about25px at1024), ample white space BETWEEN strokes. Head and shoulders together fill roughly80percent of square canvas; do not draw a full body. This is one original generated black-and-white line drawing, not a photograph or SVG. Exactly one figure and no scene.`;
const payload = {model:'openai/gpt-image-2',prompt,aspect_ratio:'1:1',quality:'medium',output_format:'png',background:'opaque',n:1,provider:{only:['openai'],allow_fallbacks:false}};
await fs.writeFile(path.join(out,'stoic.request.json'),JSON.stringify(payload,null,2));
console.log('Generating exactly one Stoic tag illustration: GPT Image 2 medium via OpenRouter/OpenAI');
const response = await fetch('https://openrouter.ai/api/v1/images',{method:'POST',headers:{Authorization:`Bearer ${key}`,'Content-Type':'application/json'},body:JSON.stringify(payload),signal:AbortSignal.timeout(360000)});
const result=await response.json();
if(!response.ok || result.error)throw new Error(`HTTP ${response.status}: ${JSON.stringify(result.error)}`);
if(result.data.length!==1 || result.data[0].media_type!=='image/png')throw new Error('Unexpected image response');
await fs.writeFile(path.join(out,'stoic.png'),Buffer.from(result.data[0].b64_json,'base64'));
await fs.writeFile(path.join(out,'stoic.receipt.json'),JSON.stringify({...result,data:result.data.map(({b64_json,...rest})=>({...rest,base64_length:b64_json.length})),model:payload.model,generated_at:new Date().toISOString()},null,2));
console.log(`STOIC COMPLETE: ${out}/stoic.png; cost USD ${result.usage.cost}`);
