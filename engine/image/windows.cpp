#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include "render.h"

namespace {
using namespace picture;
constexpr uint32_t tag=0x50494c53; // SLIP
void receive(void* bytes,size_t size) {
    if (size && std::fread(bytes,1,size,stdin)!=size) throw std::runtime_error("Input ended early");
}
uint32_t number() { uint32_t n; receive(&n,sizeof(n)); return n; }
struct Pipe final : Listener {
    int fd;
    explicit Pipe(int file):fd(file){}
    void send(const void* data,int size) {
        auto* p=static_cast<const char*>(data);
        while (size>0) {
            int n=_write(fd,p,std::min(size,65536));
            if (n<=0) ExitProcess(3); // parent closed the pipe
            p+=n;
            size-=n;
        }
    }
    void packet(int kind,int a,int b,const void* data,int length) {
        const int32_t header[]={kind,a,b,length};
        send(header,sizeof(header));
        send(data,length);
    }
    void progress(const char* stage,int done,int total) override {
        packet(1,done,total,stage,int(std::strlen(stage)));
    }
    void pixels(const uint8_t* rgb,int w,int h) override { packet(2,w,h,rgb,w*h*3); }
};
}
int main() {
    SetErrorMode(SEM_FAILCRITICALERRORS|SEM_NOGPFAULTERRORBOX|SEM_NOOPENFILEERRORBOX);
    _setmode(_fileno(stdin),_O_BINARY);
    _setmode(_fileno(stdout),_O_BINARY);
    Pipe pipe(_dup(_fileno(stdout)));
    // Send the binary protocol over a private descriptor. Unrelated runtime diagnostics
    // must not corrupt pixels, expose prompts in the process list, or block the reader.
    if (pipe.fd<0 || !std::freopen("NUL","w",stdout) || !std::freopen("NUL","w",stderr)) return 3;
    try {
        if (number()!=tag || number()!=1u) throw std::runtime_error("Unsupported image protocol");
        Request request;
        receive(request.n.data(),sizeof(request.n));
        for (auto& s : request.text) {
            auto length=number();
            if (length>32768) throw std::runtime_error("Input too long");
            s.resize(length);
            receive(s.data(),length);
        }
        generate(request,pipe);
        return 0;
    } catch (const std::exception& e) {
        pipe.packet(3,0,0,e.what(),int(std::min<size_t>(std::strlen(e.what()),1024)));
        return 1;
    } catch (...) { return 2; }
}
