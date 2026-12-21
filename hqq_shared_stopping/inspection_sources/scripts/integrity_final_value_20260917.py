"""Conservative, gold-blind extraction of an explicitly asserted final number.

Not an official scorer, reasoning verifier, or unrestricted semantic judge.
Conflicting explicit answers and unanchored prose remain unresolved.
"""
from fractions import Fraction
import re

NUMBER = r'[-+]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:\s*/\s*[-+]?\d+(?:\.\d+)?)?'
EXACT = re.compile(r'^\s*[$£€]?\s*('+NUMBER+r')\s*(?:[%$£€]|dollars?|cents?|days?|hours?|minutes?|miles?|bottles?|people|students?|tickets?|items?|years?|months?|weeks?|pounds?|feet|inches|meters?|kilometers?)?\s*[.!]?\s*$', re.I)


def normalize(s):
    s=s.replace('\\,','').replace('\\$','$').replace('−','-').replace('**','').replace('`','').strip()
    s=re.sub(r'\\(?:d?frac)\{\s*('+NUMBER+r')\s*\}\{\s*('+NUMBER+r')\s*\}',r'\1/\2',s)
    s=re.sub(r'\\(?:text|mathrm)\{([^{}]*)\}',r'\1',s)
    return s.strip(' $') if s.count('$')==2 and s.startswith('$') and s.endswith('$') else s


def number(s):
    m=EXACT.fullmatch(normalize(s))
    if not m:return None
    try:
        pieces=m.group(1).replace(',','').split('/')
        value=Fraction(pieces[0].strip())
        if len(pieces)==2:value/=Fraction(pieces[1].strip())
        return str(value)
    except (ValueError,ZeroDivisionError):return None


def extract(text):
    normalized=normalize(text)
    claims=[]
    # Boxes are explicit final assertions. Nested fractions are normalized first.
    for m in re.finditer(r'\\boxed\{([^{}]*)\}',normalized):
        v=number(m.group(1))
        if v is not None:claims.append(('boxed',v))
    for m in re.finditer(r'####\s*([^\n]*)',normalized):
        v=number(m.group(1))
        if v is not None:claims.append(('marker',v))
    for m in re.finditer(r'(?:final\s+(?:numerical\s+)?answer|answer)\s*(?:is\s*:?|:|=)\s*([^\n]*)',normalized,re.I):
        v=number(m.group(1))
        if v is not None:claims.append(('explicit_answer',v))
    # An output containing only a number/unit is also an explicit assertion.
    if not claims:
        v=number(normalized)
        if v is not None:claims.append(('whole_response',v))
    values={v for _,v in claims}
    if len(values)==1:return {'status':'resolved','value':next(iter(values)),'anchors':claims}
    return {'status':'conflicting' if len(values)>1 else 'unresolved','value':None,'anchors':claims}


def evaluate(text,reference):
    r=extract(text);gold=number(reference)
    assert gold is not None,reference
    r['correct']=None if r['status']!='resolved' else r['value']==gold
    return r


def fixtures():
    cases=[('The cost is 50+6+5 = 61.\n#### $61','61'),('Calculation 33.\n#### Final Answer\n\\boxed{33}','33'),('Reasoning 1800; buy 6 bottles.\n#### 6','6'),('#### 72','72'),('61 dollars','61'),('\\boxed{\\frac{1}{2}}','1/2'),('#### 1,000','1000'),('#### 50\n#### 60',None),('It is either 5 or 6.',None),('We have 50 dollars and spend 6 dollars.',None),('#### 6 or 72',None),('There are 12 months and 15 bottles.',None),('Answer: **$61**','61')]
    for text,value in cases:
        actual=extract(text);assert actual['value']==value,(text,value,actual)
    return {'passed':True,'fixtures':len(cases),'scope':'gold-blind explicit final numerical assertion only; ambiguous cases not forced'}


if __name__=='__main__':
    import json
    print(json.dumps(fixtures()))
