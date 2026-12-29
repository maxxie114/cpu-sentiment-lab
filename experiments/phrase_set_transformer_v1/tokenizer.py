"""Fixed text-to-phrase IDs only: no fitted scales, coefficients or predictor."""
import html,re,unicodedata
TOKENS=re.compile(r"[^\W_]+(?:'[^\W_]+)*|[!?,.;:…]",re.UNICODE)
NEGATE=frozenset(('not','never','no','none','nothing','neither','nor','hardly','without','cannot'))
END_NEG=frozenset(('!','?',',','.',';',':','…','but','however','although','yet'))
def clean(text):
    text=re.sub(r'<br\s*/?>',' ',html.unescape(text),flags=re.I)
    return ' '.join(unicodedata.normalize('NFKC',text).casefold().replace('’',"'").split())
def encode(text,vocab):
    carry=0;tokens=[]
    for word in TOKENS.findall(clean(text)):
        if word in END_NEG:carry=0
        if word in NEGATE or word.endswith("n't"):tokens.append(word);carry=5
        elif carry:tokens.append('NEG_'+word);carry-=1
        else:tokens.append(word)
    found=set()
    for n in (1,2,3):
        for i in range(len(tokens)-n+1):
            feature=vocab.get(' '.join(tokens[i:i+n]))
            if feature is not None:found.add(feature+1)
    return sorted(found) or [len(vocab)+1]
