import random, subprocess, sys
from tokenizers import Tokenizer
import json
from huggingface_hub import hf_hub_download as g
H={n:Tokenizer.from_file(g(r,'tokenizer/tokenizer.json',local_dir=n)) for n,r in (('ltx2','Lightricks/LTX-2'),)}
Q=['A woman looks at the camera and says "Hello, how are you?" while rain falls.','He shouts: "Stop!" She answers, "Never."','"""','""Hi"" there','She says ""wait"" and leaves.','A sign reads "OPEN 24/7", neon light.','"What\'s that?" he asks. "Don\'t know," she says.',
 'path C:\\new\\table "x"','\\','\\\\','a \\n b \\" c','He whispers:\n"Run."\nThen silence.','"One"\n\n"Two"\n\n\n"Three"','tab\there "x"\t"y"','She said, "It\'s 10:30."','{"scene": "desk", "lines": ["Hi", "Bye"]}','the man says (softly) "I love you", music swells',
 '"No!", "Yes!", "No!"','She says "你好" and waves.','the word "é" in quotes','ends with a quote"','"','" "','\' " \' "','He says \\"hi\\" to her','<b>"bold"</b>','\\\\server\\share "docs"','("quoted")','"...", he sighs. "..."','voice: "Ready? Set. GO!!!"']
P=['a red fox in the snow, 35mm photo','A clock at 12:30.',"It's a dog's life, isn't it?",'Elle dit « Bonjour » et sort.','Er sagt „Hallo“ und geht.','He says “Hello” and ‘bye’.','彼は「こんにちは」と言った。','一只红色的狐狸, 雪地','Dance 💃🏽🔥 party 👨‍👩‍👧','  two  spaces   three','DAYBREAK over the sea','(word:1.2) [close-up]','Привет, мир!','مرحبا بالعالم','x = y * 2; // test','line one\nline two','naïve café – déjà vu…']
rng=random.Random(1); pieces=['"','""','\\','\\\\',"'",'\n','\n\n','\t',' ','  ','hello','World','says','.',',','!','?',':','(',')','{','}','[',']','«','»','“','”','「','」','你好','é','🔥','👩‍🚀','10','</','>','$','#','@',';','=','+']
FQ=[''.join(rng.choice(pieces) for _ in range(rng.randint(2,14))) for _ in range(20000)]
import re
words=open('fk/README.md',encoding='utf-8').read()+open('fk/docs/ltx2.md',encoding='utf-8').read() if __import__('os').path.exists('fk/docs/ltx2.md') else open('fk/README.md',encoding='utf-8').read(); clean=re.sub(r'["\\]','',words)
FP=[w for w in re.split(r'(?<=[.!?:|])\s+',clean) if w][:400]+[re.sub(r'["\\\n\t]','',x) or 'x' for x in FQ[:10000]]
def run(exe,ps):
    open('in.bin','wb').write(b''.join(p.encode()+b'\0' for p in ps)); return [[int(x) for x in l.split()] for l in subprocess.run([exe,'in.bin'],capture_output=True,text=True,check=True,encoding='utf-8').stdout.splitlines()]
for name,ps in (('quotes / backslashes',Q),('plain',P),('random with quotes',FQ),('plain sentences + random',FP)):
    b,h=run(sys.argv[1],ps),run(sys.argv[2],ps); assert len(b)==len(h)==len(ps)
    for n,t in H.items():
        r=[t.encode(p,add_special_tokens=False).ids for p in ps]
        print(f'Z GEM {name:26} {n:6} n={len(ps)} master right {sum(x==y for x,y in zip(b,r))} patch right {sum(x==y for x,y in zip(h,r))}')
        w=[(p,[t.id_to_token(i) for i in x],[t.id_to_token(i) for i in y]) for p,x,y in zip(ps,h,r) if x!=y][:3]; [print('   still',repr(p)[:160],a[:30],c[:30]) for p,a,c in w]
    print(f'Z GEM {"":26} ids unchanged by the patch {sum(x==y for x,y in zip(b,h))}')
if len(sys.argv)>3:
    for p in Q[:4]:
        b=run(sys.argv[1],[p])[0]; h=run(sys.argv[2],[p])[0]; t=H['ltx2']; print(repr(p),'\n  master',[t.id_to_token(i) for i in b],'\n  patch ',[t.id_to_token(i) for i in h])
bad=sum(x!=y for n,t in H.items() for ps in (Q,P,FQ,FP) for x,y in zip(run(sys.argv[2],ps),[t.encode(p,add_special_tokens=False).ids for p in ps])); print('Z GEM VERDICT','PASS' if not bad else f'FAIL {bad}'); sys.exit(bool(bad))
