// Development-only tokenizer probe. No model weights or inference runtime.
// Build with token.cpp and an Android arm64 NDK toolchain; run the binary fixture
// produced by tools/qwen4_tokenizer_golden.py on a separate test device.
#include "token.h"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <cstring>

namespace stella {
void check(bool ok,const std::string &message) {if(!ok) throw std::runtime_error(message);}
}
using namespace stella;
struct Input {
    std::ifstream file;
    explicit Input(const char *path):file(path,std::ios::binary) {check(bool(file),"Open fixture failed");}
    int number() {
        unsigned char b[4];file.read(reinterpret_cast<char*>(b),4);check(bool(file),"Short fixture");
        uint32_t value=uint32_t(b[0])|uint32_t(b[1])<<8|uint32_t(b[2])<<16|uint32_t(b[3])<<24;
        return int32_t(value);
    }
    std::string blob() {
        int n=number();check(n>=0 && n<=(16<<20),"Fixture blob too large");
        std::string data(n,'\0');file.read(data.data(),n);check(bool(file),"Short fixture blob");return data;
    }
    std::vector<int> array() {
        int n=number();check(n>=0 && n<=(4<<20),"Fixture array too large");
        std::vector<int> out;out.reserve(n);while(n--) out.push_back(number());return out;
    }
};
int main(int argc,char **argv) {
    try {
        check(argc==2,"Usage: stella-token <golden.bin>");
        Input in(argv[1]);char magic[8];in.file.read(magic,8);
        check(std::memcmp(magic,"STQT0001",8)==0,"Fixture magic invalid");
        int count=in.number();check(count>=256 && count<=524288,"Fixture vocabulary invalid");
        VocabData data;data.chat=Chat::Qwen4;data.split=Split::Qwen4;
        data.eos=in.number();data.bos=in.number();
        for(int i=0;i<count;i++) {data.tokens.push_back(in.blob());data.kinds.push_back(in.number());}
        Tokenizer tokenizer(std::move(data));
        int tests=in.number();check(tests>0 && tests<10000,"Fixture test count invalid");
        size_t total=0;
        for(int test=0;test<tests;test++) {
            auto text=in.blob();auto cuts=in.array();auto expected=in.array();
            auto actual=tokenizer.encode(Bytes(reinterpret_cast<const byte*>(text.data()),text.size()),cuts);
            if(actual!=expected) {
                size_t at=0;while(at<actual.size() && at<expected.size() && actual[at]==expected[at]) at++;
                std::cerr<<"FAIL case="<<test<<" position="<<at<<" actual="<<(at<actual.size()?actual[at]:-1)
                    <<" expected="<<(at<expected.size()?expected[at]:-1)<<"\n";return 1;
            }
            total+=actual.size();
        }
        check(in.file.peek()==std::char_traits<char>::eof(),"Trailing fixture data");
        std::cout<<"PASS Qwen4 self-developed tokenizer: "<<tests<<" cases, "<<total<<" exact token IDs\n";
        return 0;
    } catch(const std::exception &e) {std::cerr<<e.what()<<"\n";return 2;}
}
