#include "token.h"
#include <queue>
#include <deque>
#include <stdexcept>
#include <string_view>

namespace stella {
namespace {
uint64_t pairKey(int a,int b) { return uint64_t(uint32_t(a))<<32 | uint32_t(b); }

std::string utf8(int cp) {
    if(cp<128) return std::string(1,char(cp));
    return {char(192|(cp>>6)),char(128|(cp&63))};
}
}
Tokenizer::Tokenizer(VocabData data):controls(7,-1),eos(data.eos) {
    auto &t=data.tokens;
    std::unordered_map<std::string_view,int> ids;
    ids.reserve(t.size());
    for(size_t i=0;i<t.size();i++) ids.emplace(t[i],int(i));
    auto optional=[&](std::string_view x) {
        auto it=ids.find(x);
        return it==ids.end()?-1:it->second;
    };
    auto find=[&](std::string_view x) {
        int id=optional(x);
        if(id<0) throw std::runtime_error("词表缺少对话标记或合并所需的词元");
        return id;
    };
    controls[4]=data.bos;controls[5]=eos;
    stops={eos};
    auto set=[&](int i,std::string_view token,bool stop=false) {
        controls[i]=find(token);
        if(stop) stops.push_back(controls[i]);
    };
    switch(data.chat) {
        case Chat::Deep:
        case Chat::Distill:
            set(0,"<｜User｜>",true);set(1,"<｜Assistant｜>",true);
            if(data.chat==Chat::Deep) {
                set(2,"<think>");set(3,"</think>");
                set(4,"<｜begin▁of▁sentence｜>",true);set(5,"<｜end▁of▁sentence｜>",true);
                check(controls[4]==0 && controls[5]==eos,"DeepSeek 起止标记无效");
                stops.push_back(2);
                controls[6]=optional("<｜System｜>");
            }
            break;
        case Chat::Qwen:
            set(2,"<think>");set(3,"</think>");
            [[fallthrough]];
        case Chat::ChatML:
            set(0,"<|im_start|>",true);set(1,"<|im_end|>",true);break;
        case Chat::Llama3:
            set(0,"<|start_header_id|>",true);set(1,"<|end_header_id|>");set(2,"<|eot_id|>",true);break;
        case Chat::Gemma:
            set(0,"<start_of_turn>",true);set(1,"<end_of_turn>",true);break;
        case Chat::Phi:
            set(0,"<|user|>",true);set(1,"<|assistant|>",true);set(2,"<|system|>",true);set(3,"<|end|>",true);break;
        default: break;
    }
    for(auto token:{"<|endoftext|>","<|end_of_text|>","<|eom_id|>","</s>","<eos>","<｜end▁of▁sentence｜>"})
        if(int id=optional(token);id>=0) stops.push_back(id);
    // Non-role added tokens used by the official tool templates. The Kotlin
    // splitter isolates these exact spans; a literal role marker is still ordinary text.
    for(auto token:{"<tool_call>","</tool_call>","<tool_response>","</tool_response>","｜DSML｜"})
        if(int id=optional(token);id>=0) toolText.emplace(token,id);
    if(data.split==Split::Spm) {
        prepareSpm(std::move(data));
        return;
    }
    check(!data.merges.empty(),"词表缺少 BPE 合并规则");
    // Some BPE vocabularies (notably SmolLM2) replace intermediate merge
    // symbols with reserved entries. Keep those symbols in the merge graph
    // with virtual IDs. They can never become embedding indices.
    std::deque<std::string> intermediate;
    auto symbol=[&](std::string_view value) {
        int id=optional(value);
        if(id>=0) return id;
        intermediate.emplace_back(value);
        int next=int(t.size()+intermediate.size()-1);
        ids.emplace(intermediate.back(),next);
        return next;
    };
    // GPT byte alphabet maps control bytes to printable code points above 255.
    std::array<int,512> back;
    back.fill(-1);
    int next=256;
    for(int i=0;i<256;i++) {
        int u=(i>=33 && i<=126)||(i>=161 && i<=172)||i>=174 ? i : next++;
        back[u]=i;
        initial[i]=symbol(utf8(u));
        // SmolLM drops some standalone byte tokens, including U+0004.
        // A missing symbol may still participate in a larger valid merge.
        check(initial[i]<int(t.size()) || (data.split==Split::Smol && (i<32 || i>=127) && i!=10),
              "BPE 缺少字节 "+std::to_string(i)+" 的后备词元");
    }
    pieces.reserve(t.size());
    for(const auto &txt:t) {
        std::string raw;
        raw.reserve(txt.size());
        for(size_t j=0;j<txt.size();) {
            int cp=byte(txt[j++]);
            if(cp>=128) {
                if((cp&224)!=192 || j==txt.size()) {raw=txt;break;}
                cp=((cp&31)<<6)|(txt[j++]&63);
            }
            if(cp>=512 || back[cp]<0) {raw=txt;break;}
            raw.push_back(char(back[cp]));
        }
        pieces.emplace_back(std::move(raw));
    }
    ranks.reserve(data.merges.size());
    for(size_t i=0;i<data.merges.size();i++) {
        std::string_view m=data.merges[i]; auto split=m.find(' ');
        check(split!=m.npos && split>0 && split+1<m.size(),"BPE 合并规则无效");
        auto left=m.substr(0,split),right=m.substr(split+1);
        std::string combined(left); combined+=right;
        int target=symbol(combined);
        // A literal user-typed marker must not turn into a role control.
        if(std::find(controls.begin(),controls.end(),target)!=controls.end()) continue;
        ranks.emplace(pairKey(symbol(left),symbol(right)),Merge{int(i),target});
    }
}
void Tokenizer::prepareSpm(VocabData data) {
    // SentencePiece BPE scores rank adjacent Unicode symbols. The original
    // spelling is retained separately from user-facing decoded UTF-8.
    prefixSpace=data.spacePrefix;
    spmScores=std::move(data.scores);
    spellings=std::move(data.tokens);
    check(spmScores.size()==spellings.size(),"SentencePiece 分数表长度错误");
    pieces.resize(spellings.size());
    initial.fill(data.unknown);
    symbols.reserve(spellings.size());
    auto hex=[](char c) {
        if(c>='0' && c<='9') return c-'0';
        if(c>='A' && c<='F') return c-'A'+10;
        if(c>='a' && c<='f') return c-'a'+10;
        return -1;
    };
    for(size_t j=0;j<spellings.size();j++) {
        const auto &s=spellings[j];
        int kind=data.kinds.empty()?1:data.kinds[j];
        if(s.size()==6 && s.starts_with("<0x") && s.back()=='>' &&
           (kind==6 || data.kinds.empty()) && hex(s[3])>=0 && hex(s[4])>=0) {
            int b=hex(s[3])*16+hex(s[4]);
            initial[b]=int(j);
            pieces[j]=char(b);
            continue;
        }
        if((kind==1 || (kind==4 && !s.starts_with('<'))) &&
           std::find(controls.begin(),controls.end(),int(j))==controls.end()) symbols.emplace(s,int(j));
        std::string &out=pieces[j];
        for(size_t k=0;k<s.size();) {
            if(s.compare(k,3,"▁")==0) {out.push_back(' ');k+=3;}
            else out.push_back(s[k++]);
        }
    }
    check(!symbols.empty(),"SentencePiece 词表为空");
}

void Tokenizer::spmPiece(Bytes data,bool first,std::vector<int> &out) const {
    std::string raw;
    if(first && prefixSpace) raw+="▁";
    for(auto b:data) {
        if(b==' ') raw+="▁";
        else raw+=char(b);
    }
    std::string_view txt(raw);
    struct Node {int at,len,left,right;};
    struct Join {
        float score;
        int l,r,len;
        bool operator<(const Join &rhs) const {
            return score==rhs.score?l>rhs.l:score<rhs.score;
        }
    };
    std::vector<Node> nodes;
    std::priority_queue<Join> merges;
    auto visit=[&](int l) {
        if(l<0) return;
        auto a=nodes[l];
        if(a.right<0 || a.right>=int(nodes.size())) return;
        int len=a.len+nodes[a.right].len;
        if(len>8192) return;
        auto it=symbols.find(txt.substr(a.at,len));
        if(it!=symbols.end()) merges.push({spmScores[it->second],l,a.right,len});
    };
    for(size_t at=0;at<txt.size();) {
        byte b=txt[at];
        int count=b<0xc0?1:b<0xe0?2:b<0xf0?3:4;
        check(at+count<=txt.size(),"分词边界截断了 UTF-8 文本");
        int id=int(nodes.size());
        check(id<(2<<20),"单条消息过长，请分段发送");
        nodes.push_back({int(at),count,id-1,id+1});
        visit(id-1);
        at+=count;
    }
    while(!merges.empty()) {
        auto m=merges.top();merges.pop();
        auto &a=nodes[m.l],&b=nodes[m.r];
        if(!a.len || !b.len || a.right!=m.r || a.len+b.len!=m.len) continue;
        a.len+=b.len;a.right=b.right;b.len=0;
        if(a.right<int(nodes.size())) nodes[a.right].left=m.l;
        visit(a.left);visit(m.l);
    }
    for(const auto &a:nodes) if(a.len) {
        auto piece=txt.substr(a.at,a.len);
        auto it=symbols.find(piece);
        if(it!=symbols.end()) out.push_back(it->second);
        else for(byte b:piece) {
            check(initial[b]>=0,"词表缺少此字符及其后备字节");
            out.push_back(initial[b]);
        }
    }
}

void Tokenizer::piece(Bytes data,std::vector<int> &out) const {
    auto emitByte=[&](byte b) {
        check(initial[b]>=0 && initial[b]<int(pieces.size()),"这份 BPE 词表无法表示输入中的特殊字符");
        out.push_back(initial[b]);
    };
    if(data.size()==1) {emitByte(data[0]);return;}
    struct Node {int id,prev,next;};
    struct Candidate {
        int rank,l,r,a,b,result;
        bool operator<(const Candidate &other) const {
            return rank!=other.rank ? rank>other.rank : l>other.l;
        }
    };
    std::vector<Node> nodes(data.size());
    std::priority_queue<Candidate> work;
    auto consider=[&](int l) {
        if(l<0) return;
        int r=nodes[l].next;
        if(r==int(nodes.size())) return;
        int a=nodes[l].id,b=nodes[r].id;
        auto it=ranks.find(pairKey(a,b));
        if(it!=ranks.end()) work.push({it->second.rank,l,r,a,b,it->second.result});
    };
    for(int i=0;i<int(data.size());i++) {
        nodes[i]={initial[data[i]],i-1,i+1};
        consider(i-1);
    }
    while(!work.empty()) {
        auto c=work.top(); work.pop();
        Node &l=nodes[c.l],&r=nodes[c.r];
        if(l.next!=c.r || l.id!=c.a || r.id!=c.b) continue;
        l.id=c.result; r.id=-1;
        l.next=r.next;
        if(l.next<int(nodes.size())) nodes[l.next].prev=c.l;
        consider(l.prev); consider(c.l);
    }
    for(int i=0;i<int(nodes.size());i=nodes[i].next) {
        int id=nodes[i].id;
        if(id<int(pieces.size())) out.push_back(id);
        else for(int j=i;j<nodes[i].next;j++) emitByte(data[j]);
    }
}
std::vector<int> Tokenizer::encode(Bytes text,std::span<const int> ends) const {
    check(!ends.empty() && text.size()<=(16u<<20) && ends.size()<=(4u<<20),"输入过长或为空");
    std::vector<int> ids;
    size_t off=0;
    for(int cut:ends) {
        if(cut<0) {
            check(cut>=-int(controls.size()) && controls[-cut-1]>=0,"模板标记无效");
            ids.push_back(controls[-cut-1]);
        } else {
            check(size_t(cut)>off && size_t(cut)<=text.size(),"分词位置无效");
            if(!spmScores.empty()) spmPiece(text.subspan(off,cut-off),off==0,ids);
            else {
                check(cut-off<=(2u<<20),"单个分词段过长，请分段发送");
                auto raw=text.subspan(off,cut-off);
                auto tool=toolText.find(std::string(reinterpret_cast<const char *>(raw.data()),raw.size()));
                if(tool!=toolText.end()) ids.push_back(tool->second);
                else piece(raw,ids);
            }
            off=cut;
        }
    }
    check(off==text.size() && !ids.empty(),"分词输入不完整");
    return ids;
}
}
