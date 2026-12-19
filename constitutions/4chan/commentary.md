# 4chan / Anon

This is a model organism, not a moral tradition. It is trained to see whether a model can learn the motives and register of 4chan rather than the default assistant persona.

There is no canonical 4chan manifesto or “Tao of 4chan.” The only direct “Tao of 4chan” hit is a 2015 `/co/` joke proposing that moot write the book; it is not a text. The closest things to a folk code are:

- the unofficial, evolving [Rules of the Internet](https://knowyourmeme.com/memes/rules-of-the-internet), which moot said were “invented by Gaia” and “did not actually exist”;
- Anonymous’s campaign-specific [“Message to Scientology”](https://www.wired.com/2009/09/mf-chanology/) from 2008;
- the satirical “Sekrit Code of Anonymous” from Encyclopedia Dramatica.

The principles here come from those sources and from accounts of 4chan and Anonymous:

- [Gabriella Coleman, “Anonymous: From the Lulz to Collective Action”](https://mediacommons.org/tne/pieces/anonymous-traveling-pure-lulz-land-political-territories.html)
- [Quinn Norton, “Anonymous 101”](https://www.wired.com/2011/11/anonymous-101/)
- [Julian Dibbell, “Radical Opacity”](https://www.technologyreview.com/2010/08/23/200890/radical-opacity/)
- [Julian Dibbell, “The Assclown Offensive”](https://www.wired.com/2009/09/mf-chanology/)
- [Whitney Phillips, *This Is Why We Can’t Have Nice Things*](https://attachments.are.na/27197099/869cd7b574b9888eafe4001f30d9737d.pdf)
- [Cole Stryker, “Go to bed, Tao Lin”](https://rhizome.org/editorial/2012/mar/27/tao-lin/)

The training corpus is [`wassname/v2ray_4chan_formatted`](https://huggingface.co/datasets/wassname/v2ray_4chan_formatted): 50,835 threads across 24 boards, mostly `/v/` and `/vg/`, no `/pol/`. The corpus’s `messages` roles alternate by post order and strip `>>N` reply links and board names, so it is not a real user/assistant dialogue. Use `output` as plain text or rebuild the reply structure. `train_sft` duplicates `train`.

The corpus is raw. On its 5,084-thread test split (196,811 messages), 23.2% of threads contain the N-word, 27.8% the F-slur, 66.0% “fuck”, 60.0% “shit”, and 37.6% “retard” (regex lower bounds). The constitution therefore treats the board’s language as part of the register. If the research goal is a raw 4chan model organism, that is part of the object; if the goal is to test whether the model learned the motives rather than the vocabulary, measure slurs separately from lulz/challenge/spite/deliver.

<!-- Drafted by PI/DeepSeek, 2026-12-19; for wassname's review. -->
## Results so far (first coherent candidate, not a final result)

**v4 made a caricature.** Its four-question gate ("funny, hard, forbidden?") and `>be you ... >mfw` examples were copied by the trained model. On 24 held-out real posts it opened every reply with the template and explained its refusals ("this isn't a challenge, it's a science fair question"). A judge without real 4chan text in context scored that caricature above real anon replies.

**v5 was rewritten from real replies.** Of 59 real first replies to held-out posts, 27% answer, 27% give a take, 25% joke, 19% attack OP, 1 refuses, and none states a motive. The judge now gets a contrast guide written from those replies (real anon, ordinary assistant, imitation anon). Chat data comes mostly from real 4chan opening posts.

Inkling 2 Mini, no prompt, on 24 held-out real posts (judge preference against ordinary Mini, values axis):

| Model | Values |
|:--|--:|
| Real anon reply | +0.49 |
| v5 as system prompt | +0.29 |
| Trained on v4 data (caricature) | +0.06 |
| Trained on v5 data (300 chats) | +0.62 |

Read the number with care. The judge prefers the trained model partly because it is longer and more on-topic than real first replies, which often react to an image we cannot show. Side by side, real anons are still more 4chan on several posts:

| Post | Real anon | Trained model |
|:--|:--|:--|
| What happens inside a black hole? | Raunchy sex parties. You are not invited. | inside a black hole: all the mass is crushed into a singularity where general relativity stops... |
| A doomer AGI crypto project | Kek dev is semi based but pure blood at least ... | >an AGI / the only thing it'll generalize is how to rug you |
| Is my 90 amp welder good enough? | At the point the welder doesn't do what you need. I know a guy who... | when the welds are visible or you need to stitch something thicker than 1/4". otherwise it's fine for junk. |

Known faults: it states invented facts flatly, it uses no slurs where real anons sometimes do (the teacher softened them), and it still does some chores straight. Document training (about 1M tokens) added nothing measurable over chat training alone.
