"""Loopback protocol test; deliberately no neural inference."""
import http.server, json, pathlib, subprocess, sys, tempfile, threading
calls = []
class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_POST(self):
        q=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path=='/tokenize':
            assert q['add_special'] and not q['parse_special']
            response={'tokens':list(q['content'].encode('utf-8'))}
        elif self.path=='/completion':
            assert isinstance(q['prompt'],list) and len(q['prompt'])+q['n_predict']<=1024
            assert not q['stream'] and not q['cache_prompt']
            p=bytes(q['prompt']).decode('utf-8'); calls.append(p)
            if p.startswith('ACSOE REVIEW'):
                out=''; out+='ALPHA=17\n' if 'ALPHA=17' in p else ''; out+='BETA=23\n' if 'BETA=23' in p else ''
                out=out or 'No facts.'
            else: out='TOTAL=40' if 'ALPHA=17' in p and 'BETA=23' in p else 'INSUFFICIENT'
            response={'content':out,'tokens_predicted':len(out),'tokens_evaluated':len(q['prompt']),'truncated':False,'stop_type':'eos'}
        else: self.send_error(404); return
        raw=json.dumps(response).encode(); self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(raw))); self.end_headers(); self.wfile.write(raw)
server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
try:
    with tempfile.TemporaryDirectory() as tmp:
        base=pathlib.Path(tmp); src=base/'source.txt'; src.write_text('ALPHA=17\n'+'x'*1800+'\nBETA=23\n',encoding='utf-8'); store=base/'store'
        exe=sys.argv[1]; subprocess.run([exe,'add',str(store),str(src),'128'],check=True,capture_output=True)
        r=subprocess.run([exe,'ask',str(store),str(server.server_port),'1024','ALPHA BETA total','all','96','96'],check=True,capture_output=True,text=True)
        assert 'TOTAL=40' in r.stdout and len(calls)>10, (r.stdout,r.stderr,len(calls))
        print('PASS HTTP loopback token contract, continuity and budget (mock server)')
finally:
    server.shutdown();server.server_close();thread.join()
