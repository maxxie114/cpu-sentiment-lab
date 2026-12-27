"""External byte feeder for PR77. Reads a private temporary URL from stdin, never from CLI arguments.
One validated storage redirect; no credentials, HTTP logging, staging downloads or deletions.
"""
from pathlib import Path
import argparse,hashlib,json,os,re,sys,subprocess,time,urllib.parse,logging

LIMIT=13_500_000
CHUNK=4096

class Refused(ValueError):pass

def require(ok,why):
    if not ok:raise Refused(why)

def digest(data):return hashlib.sha256(data).hexdigest()

def validate_url(s):
    p=urllib.parse.urlsplit(s)
    require(p.scheme=='https' and p.netloc=='pub.hyperagent.com' and not p.fragment and not p.query and re.fullmatch(r'/api/published/temp-download/[A-Za-z0-9_.-]+/[^/]+',p.path),'unsupported temporary transport')
    return s

def validate_size(n):require(type(n) is int and 0<n<=LIMIT,'size outside buffer allowance')

def transfer(read,write,expected,expected_hash):
    """Release the final byte only after exact size, EOF and hash; never spool the object."""
    validate_size(expected);require(re.fullmatch('[a-f0-9]{64}',expected_hash),'invalid expected digest')
    h=hashlib.sha256();n=0;parts=0;maximum=0;last=b''
    while n<expected:
        take=min(CHUNK,expected-n);piece=read(take);require(isinstance(piece,bytes) and 0<len(piece)<=take,'short or invalid stream')
        h.update(piece);n+=len(piece);parts+=1;maximum=max(maximum,len(piece));block=last+piece
        if len(block)>1:write(block[:-1])
        last=block[-1:]
    require(read(1)==b'','trailing bytes');require(h.hexdigest()==expected_hash,'stream digest mismatch');write(last)
    return {'bytes':n,'sha256':h.hexdigest(),'data_chunks':parts,'max_chunk':maximum,'verified_before_final_byte':True}

def response_check(resp,expected):
    validate_size(expected);require(resp.status_code==200,'response not 200')
    require(resp.headers.get('Content-Encoding','identity').lower() in ('identity',''),'unexpected content encoding')
    length=resp.headers.get('Content-Length');require(length is None or length==str(expected),'wrong advertised length')
    require('Content-Range' not in resp.headers,'partial content')

def storage_redirect(resp):
    require(resp.status_code==302,'unexpected storage handshake');raw=resp.headers.get('Location','');p=urllib.parse.urlsplit(raw)
    require(p.scheme=='https' and p.hostname and p.username is None and p.password is None and p.port in (443,None) and not p.fragment,'invalid storage destination')
    require('.' in p.hostname and re.fullmatch('[a-z0-9.-]+',p.hostname) and not p.hostname.endswith(('.local','.internal','.localhost')) and not p.hostname[-1].isdigit() and bool(p.path) and bool(p.query),'invalid storage route')
    return raw

def fetch(url,n,sha,writer):
    import requests
    logging.disable(logging.CRITICAL);validate_size(n);validate_url(url)
    options=dict(stream=True,allow_redirects=False,timeout=(10,30),headers={'Accept-Encoding':'identity','Cache-Control':'no-cache'})
    def body(response,hops):
        response_check(response,n);proof=transfer(response.raw.read,writer,n,sha);proof.update(http=response.status_code,redirects=hops,advertised_length='Content-Length' in response.headers);return proof
    with requests.get(url,**options) as first:
        if first.status_code==200:return body(first,0)
        next_hop=storage_redirect(first)
    # Fresh request, no copied headers or cookies. Never follow another redirect.
    with requests.get(next_hop,**options) as response:return body(response,1)

def relay(command,n,sha,url):
    """Use an argv list, not a shell pipeline. Receiver gets only bytes. Drain neither URL nor body into logs."""
    validate_size(n);validate_url(url);require(command and all(type(x) is str and url not in x for x in command),'receiver argument type')
    with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        try:
            def send(z):require(proc.stdin.write(z)==len(z),'short pipe write')
            result=fetch(url,n,sha,send)
        finally:
            proc.stdin.close()
        require(proc.wait()==0,'witness receiver failed')
    result.update(receiver_exit=0,pipe=True);return result

def denial(url):
    import requests
    logging.disable(logging.CRITICAL);validate_url(url)
    with requests.get(url,stream=True,allow_redirects=False,timeout=(10,15),headers={'Range':'bytes=0-0','Accept-Encoding':'identity','Cache-Control':'no-cache'}) as r:
        require(r.status_code in (401,403,404,410),'temporary access not confirmed revoked');return r.status_code

def input_url():
    require(not sys.stdin.isatty(),'use private input channel');line=sys.stdin.buffer.readline(8192);require(0<len(line)<8192 and not sys.stdin.buffer.read(1),'one input line only');return validate_url(line.decode('ascii').strip())

def safe_call(fn):
    try:fn()
    except Refused as err:print('Stopped:',str(err),file=sys.stderr);sys.exit(2)
    except Exception:print('Stopped: transport or local check failed; sensitive details suppressed',file=sys.stderr);sys.exit(3)

if __name__=='__main__':
    def main():
        parser=argparse.ArgumentParser();parser.add_argument('--size',type=int,required=True);parser.add_argument('--sha256',required=True);parser.add_argument('receiver',nargs=argparse.REMAINDER);a=parser.parse_args()
        require(a.receiver and a.receiver[0]=='--','separate receiver with --');print(json.dumps(relay(a.receiver[1:],a.size,a.sha256,input_url()),sort_keys=True))
    safe_call(main)
