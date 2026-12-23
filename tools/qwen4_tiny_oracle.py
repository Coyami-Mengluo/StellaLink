"""Independent pure NumPy tiny Qwen4 text oracle and GGUF fixture generator.

No Stella or GGML inference code imported. The reference is token-at-a-time
linear algebra, using float64 calculation except the model's declared F32
weights and the F16 KV/indexer cache boundaries. Synthetic data only.

python tools/qwen4_tiny_oracle.py generate DIRECTORY
python tools/qwen4_tiny_oracle.py compare DIRECTORY NATIVE_TRACE_DIRECTORY

The probe command is stella-q4-native MODEL @TOKENS TRACE_DIRECTORY.
Use a fresh trace directory and do not add weights or traces to source control.
The supplied fixture stays below the probe's native batch16 limit: exactly
one complete trace per step is required. The comparator checks the full
trace shape against prompt length and never accepts a partial last batch.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import struct
import json
import numpy as np

D, HC, RANK, LAYERS, VOCAB = 128, 2, 32, 4, 256
HEAD, H, KV, ROT = 32, 4, 1, 32
SD, KG, VG, CONV = 16, 1, 2, 4
EXPERTS, USED, FF = 3, 2, 32
IDX, IH, TOP, POOL = 32, 2, 4, 2
NGRAM, PLE_WIDTH, PLE_EOS = 3, 3, 255
MULT = [23703573157769, 20109073645365, 8052911324071]
OFFSET, SIZE = [0, 11], [11, 13]
EPS = float(np.float32(1e-6))
MASK64 = (1 << 64) - 1

def make_weights():
    rng = np.random.default_rng(7112026)
    w = {}
    def random(name, *shape, scale=.25):
        # Fan-in scaled full precision matrices, bounded convolution kernels.
        w[name] = (rng.standard_normal(shape) * scale / np.sqrt(shape[-1])).astype('<f4')
    def gamma(name, *shape):
        w[name] = (1.0 + rng.standard_normal(shape) * .10).astype('<f4')
    def hc(name, final=False):
        gamma(name+"_norm.weight", HC, D)
        random(name+"_up.weight", HC*D, RANK)
        if final:
            random(name+"_down.weight", RANK, HC*D)
        else:
            random(name+"_down_inject.weight", RANK+HC, HC*D)
    random("token_embd.weight", VOCAB,D,scale=1.0)
    random("output.weight", VOCAB,D,scale=.9)
    hc("output_hc", True)
    for l in range(LAYERS):
        b=f"blk.{l}."
        hc(b+"hc_attn");hc(b+"hc_ffn")
        if l<3:
            channels=2*KG*SD+VG*SD
            random(b+"attn_qkv_gate.weight",channels+VG*SD,D,scale=.9)
            random(b+"ssm_conv1d.weight",channels,CONV,scale=.8)
            w[b+"ssm_a"]=(-.3-rng.random(VG)).astype('<f4')
            random(b+"ssm_dt.bias",VG,scale=.7)
            random(b+"ssm_beta_alpha.weight",2*VG,D,scale=.8)
            gamma(b+"ssm_norm.weight",SD)
            random(b+"ssm_out.weight",D,VG*SD,scale=.6)
        else:
            random(b+"attn_q.weight",H*HEAD*2,D,scale=1.0)
            random(b+"attn_k.weight",KV*HEAD,D,scale=1.0)
            random(b+"attn_v.weight",KV*HEAD,D,scale=1.0)
            random(b+"attn_output.weight",D,H*HEAD,scale=.6)
            gamma(b+"attn_q_norm.weight",HEAD);gamma(b+"attn_k_norm.weight",HEAD)
            random(b+"indexer.q_proj.weight",IH*IDX,D,scale=.9)
            random(b+"indexer.k_proj.weight",IDX,D,scale=.9)
            gamma(b+"indexer.q_norm.weight",IDX);gamma(b+"indexer.k_norm.weight",IDX)
        random(b+"ffn_gate_inp.weight",EXPERTS,D,scale=.8)
        random(b+"ffn_gate_exps.weight",EXPERTS,FF,D,scale=.8)
        random(b+"ffn_up_exps.weight",EXPERTS,FF,D,scale=.8)
        random(b+"ffn_down_exps.weight",EXPERTS,D,FF,scale=.8)
        random(b+"ffn_gate_inp_shexp.weight",D,scale=.8)
        random(b+"ffn_gate_shexp.weight",FF,D,scale=.8)
        random(b+"ffn_up_shexp.weight",FF,D,scale=.8)
        random(b+"ffn_down_shexp.weight",D,FF,scale=.8)
    b="blk.1."
    random("per_layer_token_embd.weight",sum(SIZE),D//2,scale=2)
    w["per_layer_token_embd.scale"]=np.array([.73],dtype='<f4')
    random(b+"ple_key.weight",HC*D,D,scale=.8)
    random(b+"ple_value.weight",D,D,scale=.8)
    for key in ("key","query","conv"):
        gamma(b+"ple_norm_"+key+".weight",HC,D)
    random(b+"ple_conv1d.weight",HC*D,PLE_WIDTH,scale=.4)
    return w

def gguf(path,w):
    # GGUF stores dimensions fastest-axis-first; NumPy contiguous arrays are
    # slowest-axis-first. The bytes themselves require no transposition.
    u=lambda x: struct.pack("<I",x)
    q=lambda x: struct.pack("<Q",x)
    def s(value):
        data=value.encode();return q(len(data))+data
    meta={}
    def us(key,v):meta[key]=u(4)+u(v)
    def fs(key,v):meta[key]=u(6)+struct.pack("<f",v)
    def ss(key,v):meta[key]=u(8)+s(v)
    def arr(key,values):meta[key]=u(9)+u(10)+q(len(values))+b''.join(map(q,values))
    ss("general.architecture","qwen4exp");ss("general.name","Synthetic Qwen4 numerical fixture")
    ss("tokenizer.ggml.model","gpt2");ss("tokenizer.ggml.pre","qwen4")
    us("general.alignment",32);us("tokenizer.ggml.eos_token_id",PLE_EOS)
    # Native numeric probe accepts token IDs directly, so metadata-only test
    # vocabulary is sufficient. This is NOT a usable natural language model.
    meta["tokenizer.ggml.tokens"]=u(9)+u(8)+q(VOCAB)+b''.join(s(f"t{i}") for i in range(VOCAB))
    p="qwen4exp."
    for k,v in {
        "embedding_length":D,"block_count":LAYERS,"context_length":4096,
        "attention.head_count":H,"attention.head_count_kv":KV,"attention.key_length":HEAD,
        "attention.value_length":HEAD,"rope.dimension_count":ROT,"hyper_connection.count":HC,
        "hyper_connection.low_rank":RANK,"expert_count":EXPERTS,"expert_used_count":USED,
        "expert_feed_forward_length":FF,"expert_shared_feed_forward_length":FF,
        "ssm.state_size":SD,"ssm.conv_kernel":CONV,"ssm.group_count":KG,
        "ssm.time_step_rank":VG,"ssm.inner_size":SD*VG,"attention.indexer.key_length":IDX,
        "attention.indexer.head_count":IH,"attention.indexer.top_k":TOP,
        "ple.ngram_size":NGRAM,"ple.heads_per_ngram":1,"embedding_length_per_layer_input":D//2,
        "ple.conv_kernel":PLE_WIDTH,"ple.eos_token_id":PLE_EOS,
    }.items():us(p+k,v)
    fs(p+"attention.layer_norm_rms_epsilon",EPS);fs(p+"rope.freq_base",10000)
    arr(p+"attention.recurrent_layers",[1,1,1,0]);arr(p+"attention.compress_ratios",[0,0,0,POOL])
    arr(p+"ple.layers",[1]);arr(p+"ple.layer_multipliers",MULT)
    arr(p+"ple.head_offsets",OFFSET);arr(p+"ple.head_vocab_sizes",SIZE)
    header=bytearray(b"GGUF"+u(3)+q(len(w))+q(len(meta)))
    for k,v in meta.items():header+=s(k)+v
    payload=bytearray()
    for name,tensor in w.items():
        header+=s(name)+u(tensor.ndim)+b''.join(q(d) for d in reversed(tensor.shape))+u(0)+q(len(payload))
        payload+=tensor.tobytes(order="C");payload+=b'\0'*(-len(payload)%32)
    header+=b'\0'*(-len(header)%32)
    path.write_bytes(header+payload)

def sig(x):return np.exp(-np.logaddexp(0.,-x))
def silu(x):return x*sig(x)
def rms(x,g):return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+EPS)*g
def unit(x):return x/np.sqrt(np.sum(x*x,axis=-1,keepdims=True)+EPS)
def softmax(x):
    x=np.exp(x-np.max(x));return x/x.sum()
def half(x):return x.astype(np.float16).astype(np.float64)
def rotate(x,pos):
    x=x.copy();a=x[...,:ROT//2].copy();b=x[...,ROT//2:ROT].copy()
    phase=pos*10000.**(-np.arange(0,ROT,2)/ROT)
    x[...,:ROT//2]=a*np.cos(phase)-b*np.sin(phase)
    x[...,ROT//2:ROT]=b*np.cos(phase)+a*np.sin(phase)
    return x

class Oracle:
    def __init__(self, weights):
        self.w={k:v.astype(np.float64) for k,v in weights.items()}
        self.clear()
    def clear(self):
        self.tokens=[]
        self.seq=[[] for _ in range(3)]
        self.state=[np.zeros((VG,SD,SD)) for _ in range(3)]
        self.ple_seq=[];self.keys=[];self.values=[];self.index_keys=[];self.pools=[]
        self.selection=[]
    def m(self,name,x):return self.w[name+".weight"]@x
    def hc(self,b,x,final=False):
        norm=rms(x,self.w[b+"_norm.weight"])
        vec=norm.flatten()
        if final: low=self.m(b+"_down",vec)/HC;inject=None
        else:
            pair=self.m(b+"_down_inject",vec)/HC
            low,inject=pair[:RANK],2*sig(pair[RANK:])
        g=sig(self.m(b+"_up",silu(low))).reshape(HC,D)
        return np.mean(norm*g,axis=0),inject
    def ple(self,x,tok):
        b="blk.1."
        hist=[tok]
        # Left context terminates at first EOS; all more distant slots use EOS.
        prev=list(reversed(self.tokens))
        for i in range(NGRAM-1):
            if i>=len(prev) or prev[i]==PLE_EOS:hist += [PLE_EOS]*(NGRAM-len(hist));break
            hist.append(prev[i])
        hash_value=0;rows=[]
        for i,v in enumerate(hist):
            hash_value^=(v*MULT[i])&MASK64
            if i:rows.append(OFFSET[i-1]+hash_value%SIZE[i-1])
        embed=self.w["per_layer_token_embd.weight"][rows].flatten()*self.w["per_layer_token_embd.scale"][0]
        key=rms(self.m(b+"ple_key",embed).reshape(HC,D),self.w[b+"ple_norm_key.weight"])
        query=rms(x,self.w[b+"ple_norm_query.weight"])
        score=np.einsum("hd,hd->h",key,query)/np.sqrt(D)
        gate=sig(np.sign(score)*np.sqrt(np.maximum(abs(score),1e-6)))
        gated=gate[:,None]*self.m(b+"ple_value",embed)
        normal=rms(gated,self.w[b+"ple_norm_conv.weight"])
        self.ple_seq.append(normal.flatten())
        kernel=self.w[b+"ple_conv1d.weight"]
        convolution=np.zeros(HC*D)
        for j in range(PLE_WIDTH):
            at=len(self.ple_seq)-1-(PLE_WIDTH-1-j)*NGRAM
            if at>=0:convolution+=kernel[:,j]*self.ple_seq[at]
        return x+gated+silu(convolution.reshape(HC,D)),embed
    def gdn(self,l,x):
        b=f"blk.{l}.";channels=2*KG*SD+VG*SD
        raw=self.m(b+"attn_qkv_gate",x);values,z=raw[:channels],raw[channels:]
        self.seq[l].append(values)
        hist=self.seq[l][-CONV:]
        hist=[np.zeros(channels)]*(CONV-len(hist))+hist
        # Explicit causal cross-correlation over the full retained sequence.
        convolved=silu(np.einsum("tc,ct->c",hist,self.w[b+"ssm_conv1d.weight"]))
        q,k,v=np.split(convolved,[KG*SD,2*KG*SD])
        q=unit(q.reshape(KG,SD));k=unit(k.reshape(KG,SD));v=v.reshape(VG,SD)
        beta_alpha=self.m(b+"ssm_beta_alpha",x)
        beta=sig(beta_alpha[:VG]);alpha=np.logaddexp(0.,beta_alpha[VG:]+self.w[b+"ssm_dt.bias"])
        f=np.exp(self.w[b+"ssm_a"]*alpha)
        # State as K x V, independent orientation from Stella row-major V x K.
        outputs=[]
        for h in range(VG):
            key=k[h%KG];query=q[h%KG]
            state=self.state[l][h]*f[h]
            prediction=key@state
            state += np.outer(key,(v[h]-prediction)*beta[h])
            self.state[l][h]=state
            outputs.append(query@state/np.sqrt(SD))
        y=rms(np.array(outputs),self.w[b+"ssm_norm.weight"])*sig(z.reshape(VG,SD))
        return self.m(b+"ssm_out",y.flatten())
    def qsa(self,x):
        b="blk.3.";pos=len(self.tokens)
        qg=self.m(b+"attn_q",x).reshape(H,2,HEAD)
        q=rotate(rms(qg[:,0],self.w[b+"attn_q_norm.weight"]),pos)
        k=rotate(rms(self.m(b+"attn_k",x).reshape(KV,HEAD),self.w[b+"attn_k_norm.weight"]),pos)
        self.keys.append(half(k));self.values.append(half(self.m(b+"attn_v",x).reshape(KV,HEAD)))
        raw=self.m(b+"indexer.k_proj",x);self.index_keys.append(half(raw))
        count=pos+1;completed=count//POOL
        if count%POOL==0:
            pooled=np.mean(self.index_keys[-POOL:],axis=0)
            self.pools.append(half(rotate(rms(pooled,self.w[b+"indexer.k_norm.weight"]),count-POOL)))
        iq=rotate(rms(self.m(b+"indexer.q_proj",x).reshape(IH,IDX),self.w[b+"indexer.q_norm.weight"]),pos)
        scores=np.maximum(0,np.asarray(self.pools).reshape(-1,IDX)@iq.T).sum(axis=1)/np.sqrt(IDX)
        picks=np.argsort(-scores,kind="stable")[:TOP//POOL]
        selected=sorted([int(p)*POOL+a for p in picks for a in range(POOL)]+list(range(completed*POOL,count)))
        self.selection.append(selected)
        keys=np.asarray(self.keys)[selected];values=np.asarray(self.values)[selected]
        result=[]
        for h in range(H):
            key_head=h//(H//KV)
            weights=softmax(keys[:,key_head]@q[h]/np.sqrt(HEAD))
            result.append((weights@values[:,key_head])*sig(qg[h,1]))
        return self.m(b+"attn_output",np.array(result).flatten())
    def ffn(self,b,x):
        score=self.m(b+"ffn_gate_inp",x)
        ids=np.argsort(-score,kind="stable")[:USED]
        y=np.zeros(D)
        for e,p in zip(ids,softmax(score[ids])):
            hidden=silu(self.w[b+"ffn_gate_exps.weight"][e]@x)*(self.w[b+"ffn_up_exps.weight"][e]@x)
            y+=p*(self.w[b+"ffn_down_exps.weight"][e]@hidden)
        shared=silu(self.m(b+"ffn_gate_shexp",x))*self.m(b+"ffn_up_shexp",x)
        return y+sig(self.m(b+"ffn_gate_inp_shexp",x))*self.m(b+"ffn_down_shexp",shared)
    def step(self,tok):
        x=np.tile(self.w["token_embd.weight"][tok],(HC,1));tr={}
        for l in range(LAYERS):
            b=f"blk.{l}."
            if l==1:x,tr["ple_embd_-1"]=self.ple(x,tok);tr["ple_output_1"]=x.copy()
            h,inject=self.hc(b+"hc_attn",x)
            y=self.gdn(l,h) if l<3 else self.qsa(h)
            x=x+inject[:,None]*y
            h,inject=self.hc(b+"hc_ffn",x)
            x=x+inject[:,None]*self.ffn(b,h)
            tr[f"l_last_{l}"]=x.copy()
        h,_=self.hc("output_hc",x,True);tr["result_output_-1"]=self.m("output",h)
        self.tokens.append(tok)
        return tr

def generate(directory):
    directory.mkdir(parents=True,exist_ok=True)
    w=make_weights();gguf(directory/"tiny-qwen4.gguf",w);o=Oracle(w)
    # Cross 4-token sparse budget at token 5 (tail included) and select only
    # top pools when 3 complete pools exist at token 6. EOS affects PLE's
    # later n-grams but does not clear the recurrent or QSA history.
    seq=[7,33,19,55,2,89,255,101,3,145,10,55,22]
    steps=[("whole",seq),("reset",None),("chunk_a",seq[:4]),("chunk_b",seq[4:9]),("chunk_c",seq[9:]),("reset",None)]
    steps += [(f"tok_{i}",[t]) for i,t in enumerate(seq)]
    steps += [("reset",None),("repeat",seq),("reset",None),("short",[4,18,255,9,11,5,28])]
    fixture=[];expected={};picks={}
    for tag,ids in steps:
        if ids is None:o.clear();fixture.append("reset");continue
        fixture.append(tag+"\t"+",".join(map(str,ids)))
        for t in ids:tr=o.step(t)
        picks[tag]=o.selection[-1]
        for k,v in tr.items():
            file=f"{tag}__{k}.f32";expected.setdefault(tag,[]).append(file)
            np.asarray(v,dtype="<f4").tofile(directory/file)
    (directory/"tokens.txt").write_text("\n".join(fixture)+"\n",encoding="ascii")
    (directory/"expected.json").write_text(json.dumps({"outputs":expected,"selected_qsa_rows":picks},indent=2))
    print("Fixture:",directory,"steps:",len(expected),"QSA final indices:",picks["whole"])

def compare(directory,native):
    manifest=json.loads((directory/"expected.json").read_text())
    expected=manifest["outputs"]
    all_steps={"whole","chunk_a","chunk_b","chunk_c","repeat","short",
               *(f"tok_{i}" for i in range(13))}
    labels={"ple_embd_-1":D,"ple_output_1":HC*D,"result_output_-1":VOCAB,
            **{f"l_last_{i}":HC*D for i in range(LAYERS)}}
    step_lengths={}
    for line in (directory/"tokens.txt").read_text().splitlines():
        if line=="reset":continue
        step,ids=line.split("\t",1)
        if step in step_lengths:raise ValueError("Duplicated fixture step "+step)
        step_lengths[step]=len(ids.split(","))
    if set(expected)!=all_steps or set(step_lengths)!=all_steps:
        raise ValueError("Fixture must contain exactly all 19 prescribed steps")
    if any(n<1 or n>16 for n in step_lengths.values()):
        raise ValueError("Fixture requires one native batch of 1..16 tokens per step")
    worst=0.;maxabs=0.;fail=0;total=0;greedy=0;native_logits={}
    for step,files in expected.items():
        want={f"{step}__{label}.f32" for label in labels}
        if len(files)!=len(want) or set(files)!=want:
            raise ValueError("Reference manifest lacks exact tensor coverage for "+step)
        for file in files:
            label=file.removeprefix(step+"__").removesuffix(".f32")
            matches=list(native.glob(f"{step}_*_{label}.f32"))
            total+=1
            if len(matches)!=1:
                print("FAIL missing/duplicated native trace",step,label,len(matches));fail+=1;continue
            ref=np.fromfile(directory/file,dtype="<f4").astype(float)
            out=np.fromfile(matches[0],dtype="<f4").astype(float)
            expected_count=labels[label]
            # Native records full chunk activations except final logits (only
            # the last token). All prescribed chunks fit within batch16. Require
            # exact chunk length, not merely a divisible buffer or a nonempty trace.
            native_count=expected_count if label=="result_output_-1" else expected_count*step_lengths[step]
            if len(ref)!=expected_count or len(out)!=native_count:
                print("FAIL shape",step,label,len(ref),len(out),"expected",expected_count,native_count)
                fail+=1;continue
            out=out[-expected_count:]
            rel=float(np.linalg.norm(out-ref)/max(1e-12,np.linalg.norm(ref)))
            absmax=float(np.max(abs(out-ref)))
            worst=max(worst,rel);maxabs=max(maxabs,absmax)
            ok=np.isfinite(rel) and np.isfinite(absmax) and rel<2e-3 and absmax<2e-3
            if label=="result_output_-1":
                top_match=np.argmax(out)==np.argmax(ref);ok=ok and top_match
                greedy+=int(top_match);native_logits[step]=out
            if not ok:
                print("FAIL",step,label,"rel",rel,"abs",absmax);fail+=1
    print(f"Independent F32 oracle: {total-fail}/{total} tensors pass; worst relative L2 {worst:.8g}; maxabs {maxabs:.8g}; greedy {greedy}/19")
    if total!=133 or greedy!=19:return 1
    # Identical causal token prefixes must have equivalent final logits,
    # independent of chunk boundary, and full reset must replay exactly.
    pairs=[("whole","chunk_c"),("whole","tok_12"),("whole","repeat"),
           ("chunk_a","tok_3"),("chunk_b","tok_8")]
    invariants=0
    for a,b in pairs:
        if a not in native_logits or b not in native_logits:
            print("FAIL invariant missing",a,b);continue
        x,y=native_logits[a],native_logits[b]
        rel=float(np.linalg.norm(x-y)/max(1e-12,np.linalg.norm(x)))
        absolute=float(np.max(abs(x-y)))
        good=np.isfinite(rel) and rel<2e-3 and absolute<2e-3 and np.argmax(x)==np.argmax(y)
        invariants+=int(good)
        print("PASS" if good else "FAIL","invariant",a,b,"relL2",f"{rel:.8g}","maxabs",f"{absolute:.8g}")
    print(f"Chunk/reset prefix invariants: {invariants}/{len(pairs)}")
    return int(fail!=0 or invariants!=len(pairs))

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="mode",required=True)
    g=sub.add_parser("generate");g.add_argument("directory",type=Path)
    c=sub.add_parser("compare");c.add_argument("directory",type=Path);c.add_argument("native",type=Path)
    a=parser.parse_args()
    if a.mode=="generate":generate(a.directory);return 0
    return compare(a.directory,a.native)
if __name__=="__main__":raise SystemExit(main())
