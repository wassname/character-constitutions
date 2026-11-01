import fs from 'node:fs/promises';
import path from 'node:path';

// One paid refinement after thumbnail inspection. -- PI/Sol
const dir = path.resolve(import.meta.dirname, '../../.local/character-proof');
const key = JSON.parse(await fs.readFile('/home/code/.pi/agent/auth.json', 'utf8')).openrouter.key;
const slugs = ['stoic', 'buddhist', 'rules'];
const priorCost = (await Promise.all(slugs.map(async s => JSON.parse(await fs.readFile(path.join(dir, `${s}.receipt.json`), 'utf8'))))).reduce((sum,r)=>sum+r.usage.cost,0);
if (priorCost > 0.70) throw new Error('Insufficient proof budget for refinement');
const prompt = `Redraw the attached illustration as an ORIGINAL, radically simplified black-and-white editorial thumbnail. Exactly ONE quiet, humble robot gently resting one hand on ONE short classical Doric column. Preserve the robot's recognisable pear-shaped head, two antennae, black binocular eyes, round ear disc, rounded rectangular chest inset and circular shoulder joints. Preserve the relaxed unheroic posture and slight downward head tilt. Make the head 1.6 times larger relative to its body, with large clear eyes. Shorten the long legs. Keep full body, three-quarter view, fills 85 percent of square height, with white margins.
MOST IMPORTANT CHANGE: very strong BLACK OUTER CONTOUR with about 10-pixel thickness at 1024 square, and only a few selective 5-pixel inner marks. The design must be beautifully clear at 96 pixels, not a detailed engineering drawing. Use substantial solid black crescents at shoulder, elbow and knee joints to anchor the silhouette. One contour per limb, no double panel lines, no wire details or overlapping rings. Hands should be simple rounded mitten shapes with ONE thumb indication each, no separate fingers. Simplify the feet to one clean shape each with NO panel seams. Chest has just ONE inset line, not three borders. Column has ONE broad capital line, TWO bold flutes, and a simple base, nothing ornamental. No tiny lines anywhere.
Strict black ink and flat pure white background. No gray shading, no texture, no colour, no ground shadow, no text or symbols, no labels or frame. Keep the drawing modest and slightly human-drawn, not glossy, cute, heroic or corporate. This is still the same retro robot from the reference, stripped down for a tiny book-margin illustration. Not a logo, not an infographic. Only one character and one prop.`;
const payload = {model:'openai/gpt-image-2',prompt,aspect_ratio:'1:1',quality:'high',n:1,output_format:'png',background:'opaque',input_references:[{type:'image_url',image_url:{url:`data:image/png;base64,${(await fs.readFile(path.join(dir,'stoic.png'))).toString('base64')}`}}],provider:{only:['openai'],allow_fallbacks:false}};
await fs.writeFile(path.join(dir,'stoic-bold.prompt.txt'),prompt);
await fs.writeFile(path.join(dir,'stoic-bold.request.json'),JSON.stringify({...payload,input_references:['stoic.png']},null,2));
console.log('Generating one heavier-line thumbnail revision, GPT Image 2 via OpenRouter/OpenAI');
const r = await fetch('https://openrouter.ai/api/v1/images',{method:'POST',headers:{Authorization:`Bearer ${key}`,'Content-Type':'application/json'},body:JSON.stringify(payload),signal:AbortSignal.timeout(480000)});
const result=await r.json();
if(!r.ok || result.error) throw new Error(`HTTP ${r.status}: ${JSON.stringify(result.error)}`);
if(result.data.length!==1 || result.data[0].media_type!=='image/png') throw new Error('Unexpected image response');
await fs.writeFile(path.join(dir,'stoic-bold.png'),Buffer.from(result.data[0].b64_json,'base64'));
await fs.writeFile(path.join(dir,'stoic-bold.receipt.json'),JSON.stringify({...result,data:result.data.map(({b64_json,...rest})=>({...rest,base64_length:b64_json.length})),model:payload.model,generated_at:new Date().toISOString()},null,2));
console.log(`REFINEMENT COMPLETE: ${dir}/stoic-bold.png; cost USD ${result.usage.cost}; all proofs USD ${(priorCost+result.usage.cost).toFixed(6)}`);
