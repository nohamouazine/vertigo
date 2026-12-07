# Vertigo 4

French language model by [ParadoxalAI](https://paradoxalai.com). Own training code, own data, own engine.
Runs with Node.js, no GPU, no dependency.

Weights on Hugging Face: https://huggingface.co/nohamouazine/vertigo-4

When it doesn't know, it asks to read: it writes `[outil:cherche|…]`, the engine fetches the intro of the
matching French Wikipedia article, and the answer comes with the source.

```
$ npm run ask "Qui a écrit Les Misérables ?"
C'est Victor Hugo qui a écrit le roman, mais il est surtout connu pour avoir publié ce livre en 1862.

Source : Les Misérables · https://fr.wikipedia.org/wiki/Les_Misérables
```

## Run

Node.js 22.6+.

```bash
git clone https://github.com/nohamouazine/vertigo && cd vertigo
npm test                                   # engine vs training framework, same logits
npm run ask "Pourquoi le ciel est bleu ?"
npm run ask -- --no-wiki "Donne-moi trois idées de repas rapides"
```

~200 ms/token on a MacBook, 900 MB of RAM.

The smaller Vertigo 3 (97M, 89 MB) is still one line away: `npx vertigo-fr "Qui a écrit Les Misérables ?"`,
and on Hugging Face: https://huggingface.co/nohamouazine/vertigo-3

## Layout

- `model/` weights (389 MB, int8 + one scale per row), tokenizer, test vectors
- `engine/` `tokenizer.ts`, `model.ts`, `vertigo.ts` (generation + Wikipedia tool), `ask.ts`, `test.ts`
- `bench/` 150 questions and `score.ts`

388M parameters, 24 layers, 1024 context, 16k vocab. Pretrained on French Wikipedia and French web text, then
trained to chat and to call its tool. Trained on free cloud GPUs.

## Bench

150 French questions, six categories, graded by rules (no judge model). Score = mean of the categories.

| Model | Total | faits | outils | calcul | lecture | demandes | conversation |
|---|---|---|---|---|---|---|---|
| Vertigo 4 | **66.1** | 52.5 | 100.0 | 33.3 | 80.0 | 37.5 | 93.3 |
| Vertigo 3 | 54.7 | 45.0 | 100.0 | 33.3 | 60.0 | 30.0 | 60.0 |

Both runs in the training framework, 23 October (Vertigo 3) and 7 December 2026 (Vertigo 4).

Blind duel against Llama 3.2 1B on 40 everyday messages, each pair judged twice in both orders by
Qwen 3.5 9B: Vertigo 4 wins 57 % (22 wins, 2 ties, 16 losses).

It still makes mistakes: it sometimes calls a tool when it shouldn't, facts from memory are hit or miss, and
it is weak at arithmetic.

## Apps

Vertigo runs in the [ParadoxalAI app](https://paradoxalai.com/download) (Mac, Windows, Linux), the phone app and
the terminal, with a receipt on every answer.

## Licence

Apache 2.0, code and weights. contact@weareparis.eu
