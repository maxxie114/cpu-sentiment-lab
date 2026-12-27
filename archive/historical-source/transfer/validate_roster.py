"""Validate source-lead metadata only; never inspect sentences, labels, or predictions."""
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

FIELDS={'film','article_title','author','publisher','publication_year','article_url','license_evidence_url','license'}
BANNED={'rating','ratings','sentiment','label','labels','prediction','predictions','sentence','sentences','text'}


def validate(roster):
    items=roster['items']
    if not isinstance(items,list) or not items:raise ValueError('Expected source leads')
    urls=set();films=set();publishers=Counter()
    for item in items:
        if set(item)&BANNED:raise ValueError('A label, rating, sentence, text or prediction field is forbidden')
        if set(item)!=FIELDS:raise ValueError('Unexpected metadata schema')
        if any(not isinstance(item[k],str) or not item[k].strip() for k in FIELDS-{'publication_year'}):raise ValueError('Missing metadata')
        if not isinstance(item['publication_year'],int) or not 1900<=item['publication_year']<=2100:raise ValueError('Invalid year')
        if item['license']!='CC BY 4.0':raise ValueError('License metadata needs manual review')
        for k in ('article_url','license_evidence_url'):
            u=urlparse(item[k])
            if u.scheme!='https' or not u.netloc or u.username or u.password:raise ValueError('Expected a public HTTPS source')
        if item['article_url'] in urls or item['film'].casefold() in films:raise ValueError('Duplicate review or film lead')
        urls.add(item['article_url']);films.add(item['film'].casefold());publishers[item['publisher']]+=1
    return dict(source_leads=len(items),distinct_films=len(films),publishers=len(publishers),
                lead_counts_by_publisher=dict(sorted(publishers.items())),
                passes_metadata_count_checks_only=(len(films)>=600 and len(publishers)>=3 and max(publishers.values())/len(items)<=0.4),
                warning='Passing counts alone would not establish rights, source independence, full sampling eligibility, or human sentiment labels.')


if __name__=='__main__':
    root=Path(__file__).parent
    print(json.dumps(validate(json.loads((root/'review_roster.json').read_text())),indent=2,sort_keys=True))
