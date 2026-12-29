"""Authored, weakly labelled pattern examples; no LLM/API or benchmark text."""
import hashlib
import json
import random

POS = ['excellent', 'wonderful', 'delightful', 'impressive', 'enjoyable', 'superb', 'engaging', 'beautiful', 'entertaining', 'memorable', 'charming', 'satisfying']
NEG = ['terrible', 'awful', 'disappointing', 'boring', 'unpleasant', 'dreadful', 'tedious', 'painful', 'annoying', 'forgettable', 'dull', 'frustrating']
ITEMS = ['film', 'story', 'performance', 'book', 'show', 'experience', 'production', 'presentation']
NEUTRAL = ['There were several parts.', 'I encountered it on a Tuesday.', 'The account included a name and a location.', 'It took place over some time.', 'I considered the beginning and the ending.', 'There were details about the setting.', 'I had time to reflect afterward.', 'The description mentioned a room.', 'I read the information twice.', 'It was discussed in the afternoon.', 'The event had a starting time.', 'I remember where I was.']


def generate(seed=20270102, train_n=10000, heldout_n=2000):
    rng = random.Random(seed)
    result = {}
    all_texts = set()
    for split, n in [('train', train_n), ('heldout', heldout_n)]:
        rows = []
        for index in range(n):
            y = index % 2
            family = (index // 2) % 5
            while True:
                quality = rng.choice(POS if y else NEG)
                opposite = rng.choice(NEG if y else POS)
                item = rng.choice(ITEMS)
                verdict = 'liked it' if y else 'disliked it'
                if split == 'train':
                    texts = [
                        f'Overall, the {item} was {quality}. I {verdict}.',
                        f'A few moments were {opposite}, but overall the {item} was {quality}. I {verdict}.',
                        f'I did not find the {item} {opposite}. My overall judgment is {quality}; I {verdict}.',
                        f'I expected a {opposite} {item}. Instead, it turned out {quality}. I {verdict}.',
                        f'The title used the word {opposite}. That was only the title: the actual {item} was {quality}. I {verdict}.',
                    ]
                else:
                    texts = [
                        f'My final assessment of this {item}: {quality}. In short, I {verdict}.',
                        f'Despite some {opposite} elements, my final assessment of the {item} is {quality}. In short, I {verdict}.',
                        f'Calling this {item} {opposite} would be wrong. I found it {quality}; in short, I {verdict}.',
                        f'The {item} was supposed to be {opposite}, judging by my expectations. The reality was {quality}. In short, I {verdict}.',
                        f'Someone used {opposite} as a name in the description. My own judgment of the {item}, however, is {quality}. In short, I {verdict}.',
                    ]
                length = rng.choice([0, 2, 12])
                context = ' '.join(rng.sample(NEUTRAL, length))
                sentence = texts[family]
                if rng.random() < 0.75:
                    sentence = sentence.replace(f' In short, I {verdict}.', '').replace(f'; in short, I {verdict}.', '.').replace(f' I {verdict}.', '')
                    sentence = sentence.rstrip(' ;,')
                    if not sentence.endswith(('.', '!', '?')):
                        sentence += '.'
                # Both positive and negative examples get identical context rules.
                text = (context + ' ' + sentence).strip()
                if text not in all_texts:
                    all_texts.add(text)
                    break
            rows.append(dict(text=text, label=y, family=['direct', 'contrast', 'negation', 'expectation', 'irrelevant_context'][family], neutral_sentences=length, split=split, weak_label=True))
        result[split] = rows
    assert set(r['text'] for r in result['train']).isdisjoint(r['text'] for r in result['heldout'])
    return result


def fingerprint(ids):
    return hashlib.sha256(json.dumps(list(map(int, ids)), separators=(',', ':')).encode()).hexdigest()
